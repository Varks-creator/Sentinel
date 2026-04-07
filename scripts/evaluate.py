#!/usr/bin/env python3"""
Evaluate tracker output against MOT17 ground truth using py-motmetrics.

Usage:
    pip install motmetrics
    python scripts/evaluate.py --gt data/mot17/gt.txt --pred results/pred.txt

Output format expected (MOT challenge format):
    frame_id, track_id, x, y, w, h, conf, -1, -1, -1
"""
import argparse
import numpy as np

def load_mot(filepath):
    """Load a MOT format file into a dict: {frame_id: [[x,y,w,h,track_id], ...]}"""
    data = {}
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame  = int(parts[0])
            tid    = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if frame not in data:
                data[frame] = []
            data[frame].append([x, y, w, h, tid])
    return data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt",   required=True, help="Ground truth MOT file")
    parser.add_argument("--pred", required=True, help="Tracker output MOT file")
    args = parser.parse_args()

    try:
        import motmetrics as mm
    except ImportError:
        print("Install py-motmetrics: pip install motmetrics")
        return

    gt   = load_mot(args.gt)
    pred = load_mot(args.pred)

    acc = mm.MOTAccumulator(auto_id=True)

    all_frames = sorted(set(list(gt.keys()) + list(pred.keys())))
    for frame in all_frames:
        gt_dets   = gt.get(frame, [])
        pred_dets = pred.get(frame, [])

        gt_ids  = [d[4] for d in gt_dets]
        pred_ids = [d[4] for d in pred_dets]

        gt_boxes   = np.array([[d[0], d[1], d[0]+d[2], d[1]+d[3]] for d in gt_dets])   if gt_dets   else np.empty((0,4))
        pred_boxes = np.array([[d[0], d[1], d[0]+d[2], d[1]+d[3]] for d in pred_dets]) if pred_dets else np.empty((0,4))

        if len(gt_boxes) > 0 and len(pred_boxes) > 0:
            distances = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=0.5)
        else:
            distances = np.empty((len(gt_ids), len(pred_ids)))

        acc.update(gt_ids, pred_ids, distances)

    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=["num_frames","mota","motp","idf1","num_switches","num_fragmentations"], name="tracker")

    print(mm.io.render_summary(summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))

if __name__ == "__main__":
    main()
