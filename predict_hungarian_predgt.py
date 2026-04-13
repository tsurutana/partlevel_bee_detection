"""
YOLOv11 + Part-Level Hungarian Matching によるミツバチカウントスクリプト

使用例:
  # Proposed (YOLOv11版 full matching)
  python predict_hungarian.py --detectors wholebody abdomen head

  # Ablation: Wholebody only
  python predict_hungarian.py --detectors wholebody

  # Ablation: Abdomen only
  python predict_hungarian.py --detectors abdomen

  # Ablation: Head only
  python predict_hungarian.py --detectors head

  # Ablation: Abdomen + Wholebody matching
  python predict_hungarian.py --detectors wholebody abdomen

  # Ablation: Head + Wholebody matching
  python predict_hungarian.py --detectors wholebody head

論文との対応:
  - スライディング窓: 300x300, stride=200 (論文 "Image splitting and object detection")
  - NMS IoU閾値: 0.3 (論文 Table 2)
  - IoP評価閾値: 0.3 (論文 Table 3)
  - カウント式: N = |wholebody| + |unmatched abdomen| + |unmatched head| (論文 式(2))
  - マッチング: abdomen→body が先、head→body が後 (dual-stage, 論文 "Matching bounding boxes")
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


# ============================================================
# 定数・デフォルト設定
# ============================================================

WINDOW_SIZE = 300
STRIDE = 200
NMS_IOU_THRESHOLD = 0.3   # 論文 Table 2
IOP_THRESHOLD = 0.3        # 論文 Table 3

# デフォルトconf閾値 (論文 Table 2 に準拠)
DEFAULT_CONF = {
    'wholebody': 0.5,
    'abdomen':   0.5,
    'head':      0.4,
}

# デフォルトモデルパス
DEFAULT_MODEL_PATH = {
    'wholebody': 'runs/detect/bee_wholebody_288px/weights/best.pt',
    'abdomen':   'runs/detect/bee_abdomen_288px/weights/best.pt',
    'head':      'runs/detect/bee_head_288px/weights/best.pt',
}

# テスト画像の密度カテゴリ (画像番号 → density)
DENSITY_MAP = {1: 'low', 2: 'low', 3: 'medium', 4: 'medium', 5: 'high', 6: 'high'}

# GTラベルディレクトリ (density × detector_type)
# 各検出器に対応するGTラベルが別ディレクトリに存在する前提
# 例: yolo_bee_dataset/test/labels, yolo_bee_dataset_abdomen/test/labels, etc.
DEFAULT_LABEL_DIR = {
    'wholebody': 'yolo_bee_dataset_wholebody/test/labels_wholebody',
    'abdomen':   'yolo_bee_dataset_abdomen/test/labels',
    'head':      'yolo_bee_dataset_head/test/labels',
    'matching':  'yolo_bee_dataset_wholebody/test/labels_matching',
}


# ============================================================
# スライディング窓推論
# ============================================================

def sliding_window_predict(model, image_path, conf_threshold, device):
    """
    スライディング窓方式で1枚の画像を推論し、絶対座標のbboxリストを返す。

    Args:
        model: ロード済みYOLOモデル
        image_path: 画像パス
        conf_threshold: 信頼度閾値
        device: 'cuda' or 'cpu'

    Returns:
        detections: list of {'x1', 'y1', 'x2', 'y2', 'conf'}  (元画像絶対座標)
        img_w, img_h: 元画像サイズ
    """
    img = Image.open(image_path)
    img_w, img_h = img.size

    # ウィンドウ位置リストを生成 (論文: stride=200, 端部は画像に合わせてクリップ)
    def make_positions(total, size, stride):
        positions = list(range(0, total - size + 1, stride))
        if not positions or positions[-1] < total - size:
            positions.append(total - size)
        return positions

    y_positions = make_positions(img_h, WINDOW_SIZE, STRIDE)
    x_positions = make_positions(img_w, WINDOW_SIZE, STRIDE)

    all_detections = []

    for y in y_positions:
        for x in x_positions:
            window = img.crop((x, y, x + WINDOW_SIZE, y + WINDOW_SIZE))
            results = model.predict(
                source=window,
                conf=conf_threshold,
                device=device,
                verbose=False,
            )
            if results and len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    all_detections.append({
                        'x1': float(xyxy[0]) + x,
                        'y1': float(xyxy[1]) + y,
                        'x2': float(xyxy[2]) + x,
                        'y2': float(xyxy[3]) + y,
                        'conf': float(box.conf[0]),
                    })

    # NMS (論文: IoU=0.3, 検出タイプ別に独立適用)
    detections = _nms(all_detections, NMS_IOU_THRESHOLD)
    return detections, img_w, img_h


def _nms(detections, iou_threshold):
    """信頼度降順でgreedy NMS。"""
    if not detections:
        return []
    detections = sorted(detections, key=lambda d: d['conf'], reverse=True)
    keep = []
    while detections:
        best = detections.pop(0)
        keep.append(best)
        detections = [d for d in detections if _iou_xyxy(best, d) < iou_threshold]
    return keep


def _iou_xyxy(a, b):
    ix1 = max(a['x1'], b['x1'])
    iy1 = max(a['y1'], b['y1'])
    ix2 = min(a['x2'], b['x2'])
    iy2 = min(a['y2'], b['y2'])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a['x2'] - a['x1']) * (a['y2'] - a['y1'])
    area_b = (b['x2'] - b['x1']) * (b['y2'] - b['y1'])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ============================================================
# Hungarian Matching
# ============================================================

def _iou_boxes(a, b):
    """dict形式の2 boxのIoUを計算。"""
    return _iou_xyxy(a, b)


def hungarian_match(part_boxes, whole_boxes):
    """
    part_boxes を whole_boxes にマッチングする (論文 式(1a)(1b))。

    コスト行列: C(i,j) = 1 - IoU(part_i, whole_j)
    前処理: 全whole_boxとのIoUが0の行（overlap皆無）を除外 (論文 "preprocessing step")
    最適化: scipy.optimize.linear_sum_assignment (Hungarian algorithm)

    Args:
        part_boxes: list of bbox dict (abdomen or head)
        whole_boxes: list of bbox dict (wholebody)

    Returns:
        matched_whole_indices: マッチされたwhole_boxのインデックス集合
        unmatched_part_indices: マッチされなかったpart_boxのインデックスリスト
    """
    if not part_boxes or not whole_boxes:
        return set(), list(range(len(part_boxes)))

    n_part = len(part_boxes)
    n_whole = len(whole_boxes)

    # IoU行列を計算
    iou_matrix = np.zeros((n_part, n_whole))
    for i, p in enumerate(part_boxes):
        for j, w in enumerate(whole_boxes):
            iou_matrix[i, j] = _iou_boxes(p, w)

    # 全whole_boxとのIoUが0の行を除外 (論文の前処理)
    valid_part_indices = [i for i in range(n_part) if np.any(iou_matrix[i] > 0)]
    invalid_part_indices = [i for i in range(n_part) if i not in valid_part_indices]

    if not valid_part_indices:
        return set(), list(range(n_part))

    cost_matrix = 1.0 - iou_matrix[valid_part_indices, :]  # shape: (valid_n_part, n_whole)

    # Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matched_whole_indices = set()
    matched_valid_part_indices = set()

    for r, c in zip(row_ind, col_ind):
        # マッチング後もIoU=0のペアは無効 (論文 Discussion: re-check after matching)
        if iou_matrix[valid_part_indices[r], c] > 0:
            matched_whole_indices.add(c)
            matched_valid_part_indices.add(r)

    # マッチされなかったpart (valid中でマッチ失敗 + 最初から除外されたもの)
    unmatched_part_indices = (
        [valid_part_indices[r] for r in range(len(valid_part_indices))
         if r not in matched_valid_part_indices]
        + invalid_part_indices
    )

    return matched_whole_indices, unmatched_part_indices


def count_with_matching(detectors, det_results):
    """
    論文 式(2) に基づくカウントと最終bbox集合の生成。
    N = |wholebody| + |unmatched abdomen| + |unmatched head|

    Args:
        detectors: 使用する検出器リスト (例: ['wholebody', 'abdomen', 'head'])
        det_results: {detector_name: list of bbox dict}

    Returns:
        final_boxes: 最終的なbboxリスト
        stats: デバッグ用の内訳dict
    """
    whole_boxes    = det_results.get('wholebody', [])
    abdomen_boxes  = det_results.get('abdomen', [])
    head_boxes     = det_results.get('head', [])

    has_whole   = 'wholebody' in detectors
    has_abdomen = 'abdomen'   in detectors
    has_head    = 'head'      in detectors

    stats = {}

    # --- マッチングなし（部位単体）---
    if not has_whole:
        # wholebody なし: 部位のみをそのままカウント
        final_boxes = abdomen_boxes + head_boxes
        stats['mode'] = 'part_only'
        return final_boxes, stats

    # --- Wholebody あり: dual-stage matching ---
    # Stage 1: abdomen → wholebody
    unmatched_abdomen = list(range(len(abdomen_boxes)))
    matched_by_abdomen = set()

    if has_abdomen and abdomen_boxes:
        matched_by_abdomen, unmatched_abdomen = hungarian_match(abdomen_boxes, whole_boxes)
        stats['abdomen_matched'] = len(matched_by_abdomen)
        stats['abdomen_unmatched'] = len(unmatched_abdomen)

    # Stage 2: head → wholebody (same set of whole_boxes, 論文通り)
    unmatched_head = list(range(len(head_boxes)))
    matched_by_head = set()

    if has_head and head_boxes:
        matched_by_head, unmatched_head = hungarian_match(head_boxes, whole_boxes)
        stats['head_matched'] = len(matched_by_head)
        stats['head_unmatched'] = len(unmatched_head)

    # 最終bbox: 全wholebody + unmatched abdomen + unmatched head
    final_boxes = (
        whole_boxes
        + [abdomen_boxes[i] for i in unmatched_abdomen]
        + [head_boxes[i] for i in unmatched_head]
    )

    stats['mode'] = 'matching'
    stats['wholebody_count'] = len(whole_boxes)
    stats['final_count'] = len(final_boxes)

    return final_boxes, stats


# ============================================================
# IoP評価
# ============================================================

def _iop(pred, gt):
    """
    IoP = Intersection / Prediction area
    pred, gt: {'x1','y1','x2','y2',...} or [x1,y1,x2,y2]
    """
    if isinstance(pred, dict):
        px1, py1, px2, py2 = pred['x1'], pred['y1'], pred['x2'], pred['y2']
    else:
        px1, py1, px2, py2 = pred[:4]
    if isinstance(gt, list):
        gx1, gy1, gx2, gy2 = gt[:4]
    else:
        gx1, gy1, gx2, gy2 = gt['x1'], gt['y1'], gt['x2'], gt['y2']

    ix1 = max(px1, gx1)
    iy1 = max(py1, gy1)
    ix2 = min(px2, gx2)
    iy2 = min(py2, gy2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    pred_area = (px2 - px1) * (py2 - py1)
    return inter / pred_area if pred_area > 0 else 0.0


def evaluate_iop(pred_boxes, gt_boxes_xyxy, iop_threshold=IOP_THRESHOLD):
    """
    IoPベースでTP/FP/FNを計算。
    元コード (predict_sliding_window_iop.py) に合わせて
    「各予測に対して最大IoPのGTをマッチ」する方向で計算。

    pred_boxes: list of bbox dict (絶対座標)
    gt_boxes_xyxy: list of [x1, y1, x2, y2] (絶対座標)
    """
    matched_gt = set()
    matched_pred = set()

    # 各予測に対して最大IoPのGTをマッチ (predict_sliding_window_iop.py と同方向)
    for pi, pred in enumerate(pred_boxes):
        best_iop = 0
        best_gi = -1
        for gi, gt in enumerate(gt_boxes_xyxy):
            if gi in matched_gt:
                continue
            iop = _iop(pred, gt)
            if iop > best_iop:
                best_iop = iop
                best_gi = gi
        if best_iop >= iop_threshold and best_gi != -1:
            matched_pred.add(pi)
            matched_gt.add(best_gi)

    tp = len(matched_pred)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes_xyxy) - len(matched_gt)
    return tp, fp, fn


def load_gt_xyxy(label_path, img_w, img_h):
    """
    YOLO形式ラベル (正規化xywh) を絶対座標xyxyに変換して返す。
    """
    gt_boxes = []
    if not label_path.exists():
        return gt_boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            xc, yc, w, h = [float(v) for v in parts[1:5]]
            x1 = (xc - w / 2) * img_w
            y1 = (yc - h / 2) * img_h
            x2 = (xc + w / 2) * img_w
            y2 = (yc + h / 2) * img_h
            gt_boxes.append([x1, y1, x2, y2])
    return gt_boxes


# ============================================================
# メイン評価ループ
# ============================================================

def get_density(img_name):
    import re
    m = re.search(r'(\d+)', img_name)
    if m:
        return DENSITY_MAP.get(int(m.group(1)), 'unknown')
    return 'unknown'


def run_evaluation(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    detectors = args.detectors
    print(f"Detectors: {detectors}")

    # --- モデルのロード・存在確認 ---
    models = {}
    for det in detectors:
        path = args.model_paths.get(det, DEFAULT_MODEL_PATH[det])
        if not Path(path).exists():
            print(f"[ERROR] Model not found: {path}")
            sys.exit(1)
        print(f"Loading {det}: {path}")
        models[det] = YOLO(path)

    # --- conf閾値 ---
    conf = {
        'wholebody': args.conf_wholebody,
        'abdomen':   args.conf_abdomen,
        'head':      args.conf_head,
    }

    # --- 評価対象GTラベルの決定 ---
    # wholebody単体        -> labels_wholebody
    # wholebody + 部位     -> labels_matching (全個体数)
    # 部位単体             -> 各部位のGT
    # 複数部位のみ(whole無) -> labels_matching
    if detectors == ['wholebody']:
        eval_label_dir = Path(args.label_dirs.get('wholebody', DEFAULT_LABEL_DIR['wholebody']))
    elif 'wholebody' in detectors:
        eval_label_dir = Path(args.label_dirs.get('matching', DEFAULT_LABEL_DIR['matching']))
    elif len(detectors) == 1:
        eval_label_dir = Path(args.label_dirs.get(detectors[0], DEFAULT_LABEL_DIR[detectors[0]]))
    else:
        eval_label_dir = Path(args.label_dirs.get('matching', DEFAULT_LABEL_DIR['matching']))

    test_image_dir = Path(args.test_image_dir)
    image_files = sorted(test_image_dir.glob('*.jpg'))

    if not image_files:
        print(f"[ERROR] No .jpg images found in {test_image_dir}")
        sys.exit(1)

    # --- 密度別集計 ---
    density_stats = {
        'low':     {'tp': 0, 'fp': 0, 'fn': 0},
        'medium':  {'tp': 0, 'fp': 0, 'fn': 0},
        'high':    {'tp': 0, 'fp': 0, 'fn': 0},
        'overall': {'tp': 0, 'fp': 0, 'fn': 0},
    }

    print(f"\n{'='*60}")
    print("Processing images...")
    print(f"{'='*60}")

    for img_path in image_files:
        density = get_density(img_path.name)
        print(f"\n[{img_path.name}] density={density}")

        # 各検出器で推論
        det_results = {}
        for det in detectors:
            dets, img_w, img_h = sliding_window_predict(
                models[det], img_path, conf[det], device
            )
            det_results[det] = dets
            print(f"  {det}: {len(dets)} detections (after NMS)")

        # Hungarian matching + カウント (論文 式(2))
        final_boxes, stats = count_with_matching(detectors, det_results)
        print(f"  Final count: {len(final_boxes)}")
        if 'abdomen_matched' in stats:
            print(f"  Abdomen matched: {stats['abdomen_matched']}, unmatched: {stats['abdomen_unmatched']}")
        if 'head_matched' in stats:
            print(f"  Head matched: {stats['head_matched']}, unmatched: {stats['head_unmatched']}")

        # GTロード
        label_path = eval_label_dir / (img_path.stem + '.txt')
        gt_boxes = load_gt_xyxy(label_path, img_w, img_h)
        print(f"  GT count: {len(gt_boxes)}")

        # IoP評価
        tp, fp, fn = evaluate_iop(final_boxes, gt_boxes, IOP_THRESHOLD)
        print(f"  TP={tp}, FP={fp}, FN={fn}")

        if density in density_stats:
            density_stats[density]['tp'] += tp
            density_stats[density]['fp'] += fp
            density_stats[density]['fn'] += fn
        density_stats['overall']['tp'] += tp
        density_stats['overall']['fp'] += fp
        density_stats['overall']['fn'] += fn

    # --- 結果表示 ---
    print(f"\n{'='*60}")
    print(f"Results: detectors={detectors}")
    print(f"{'='*60}")
    print(f"{'Category':<12} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'TP':>5} {'FP':>5} {'FN':>5}")
    print(f"{'-'*60}")

    results = []
    for density in ['low', 'medium', 'high', 'overall']:
        s = density_stats[density]
        tp, fp, fn = s['tp'], s['fp'], s['fn']
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        label     = density.capitalize()
        print(f"{label:<12} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f} {tp:>5} {fp:>5} {fn:>5}")
        results.append({
            'category': label,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp, 'fp': fp, 'fn': fn,
        })

    print(f"{'='*60}")

    # CSV保存
    if args.output_csv:
        import csv
        with open(args.output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['category', 'precision', 'recall', 'f1', 'tp', 'fp', 'fn'])
            writer.writeheader()
            writer.writerows(results)
        print(f"Saved: {args.output_csv}")

    return results


# ============================================================
# 引数パーサー
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='YOLOv11 + Hungarian Matching for Honeybee Counting',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        '--detectors', nargs='+',
        choices=['wholebody', 'abdomen', 'head'],
        required=True,
        help='使用する検出器 (複数指定可)',
    )

    # 画像・ラベルディレクトリ
    parser.add_argument('--test_image_dir', default='yolo_bee_dataset_wholebody/test/images')
    parser.add_argument('--label_wholebody', default=DEFAULT_LABEL_DIR['wholebody'],
                        help='Wholebody GTラベルディレクトリ')
    parser.add_argument('--label_abdomen',   default=DEFAULT_LABEL_DIR['abdomen'])
    parser.add_argument('--label_head',      default=DEFAULT_LABEL_DIR['head'])
    parser.add_argument('--label_matching',  default=DEFAULT_LABEL_DIR['matching'],
                        help='マッチング後評価用GTラベル (通常はwholebody GT)')

    # モデルパス
    parser.add_argument('--model_wholebody', default=DEFAULT_MODEL_PATH['wholebody'])
    parser.add_argument('--model_abdomen',   default=DEFAULT_MODEL_PATH['abdomen'])
    parser.add_argument('--model_head',      default=DEFAULT_MODEL_PATH['head'])

    # conf閾値
    parser.add_argument('--conf_wholebody', type=float, default=DEFAULT_CONF['wholebody'])
    parser.add_argument('--conf_abdomen',   type=float, default=DEFAULT_CONF['abdomen'])
    parser.add_argument('--conf_head',      type=float, default=DEFAULT_CONF['head'])

    # 出力
    parser.add_argument('--output_csv', default=None,
                        help='結果をCSVに保存するパス (省略可)')

    args = parser.parse_args()

    # dict形式に整理
    args.model_paths = {
        'wholebody': args.model_wholebody,
        'abdomen':   args.model_abdomen,
        'head':      args.model_head,
    }
    args.label_dirs = {
        'wholebody': args.label_wholebody,
        'abdomen':   args.label_abdomen,
        'head':      args.label_head,
        'matching':  args.label_matching,
    }

    return args


# ============================================================
# エントリポイント
# ============================================================

if __name__ == '__main__':
    args = parse_args()
    run_evaluation(args)
