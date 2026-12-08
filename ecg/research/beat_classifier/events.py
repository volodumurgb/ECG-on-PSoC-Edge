"""Shared event schema and conservative end-to-end scoring (all times at 200 Hz).

Every reference beat and every unmatched detection occurs exactly once. Predictions
on excluded annotations count as false positives for their predicted class; their
unknown true class is never coerced to N. Missing/rejected windows are not classifier
confusion entries, but count in end-to-end recall. Boundary losses remain explicit.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CLASSES = ('N', 'S', 'V', 'B')
FS = 200


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def csv_rows(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)


def align(record, refs, symbols, peaks, predictions, samples, qualities=None, probabilities=None):
    # Import lazily so metrics/report generation do not require torch or WFDB.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'qrs'))
    from compare import match
    mapping = {s:i for i,group in enumerate(('Nej','AaJS','VE','LR')) for s in group}
    pairs = match(refs, peaks, 30)
    by_ref = dict(pairs.tolist())
    matched = set(pairs[:,1].tolist())
    qualities = qualities or {}
    probabilities = probabilities or {}
    rows = []
    def row(i, j):
        ref = int(refs[i]) if i is not None else None
        peak = int(peaks[j]) if j is not None else None
        truth = mapping.get(str(symbols[i])) if i is not None else None
        pred = predictions.get(peak)
        eligible = ref is not None and 128 <= ref <= samples-128
        reasons = qualities.get(peak, [])
        if i is None:
            status = 'unmatched_detection'
        elif not eligible:
            status = 'reference_boundary'
        elif j is None:
            status = 'missed_peak'
        elif peak < 128 or peak > samples-128:
            status = 'detector_boundary'
        elif pred == 4:
            status = 'rejected'
        elif pred is None:
            status = 'reply_missing'
        else:
            status = 'classified'
        at = ref if ref is not None else peak
        return {'record': str(record), 'sample_index': at, 'time_s': at/FS,
                'reference_peak_sample': ref, 'detected_peak_sample': peak,
                'timing_error_ms': (peak-ref)*5 if ref is not None and peak is not None else None,
                'annotation': str(symbols[i]) if i is not None else None,
                'true_class': CLASSES[truth] if truth is not None else None,
                'predicted_class': CLASSES[pred] if pred is not None and 0 <= pred < 4 else None,
                'reference_window_complete': eligible, 'status': status,
                'quality_status': 'unusable' if pred==4 else ('usable' if pred is not None else 'unavailable'),
                'quality_reasons': reasons, 'probabilities': probabilities.get(peak),
                'window_complete_sample': peak+127 if peak is not None else None,
                'prediction_available_sample': None,
                'timing_scope':'window_complete_sample is a data-collection bound; availability requires execution/transport timing'}
    for i in range(len(refs)):
        rows.append(row(i, by_ref.get(i)))
    for j in range(len(peaks)):
        if j not in matched:
            rows.append(row(None, j))
    return sorted(rows, key=lambda e:(e['sample_index'], e['reference_peak_sample'] is None))


def metrics(rows, seconds):
    matrix = np.zeros((4,4),dtype=int)
    status = Counter(e['status'] for e in rows)
    classes = {}
    for e in rows:
        t,p = e['true_class'],e['predicted_class']
        if t in CLASSES and p in CLASSES and e['status']=='classified':
            matrix[CLASSES.index(t),CLASSES.index(p)] += 1
    for c in CLASSES:
        reference = [e for e in rows if e['true_class']==c]
        # Predictions associated with boundary/excluded beats are retained for precision.
        tp = sum(e['predicted_class']==c and e['status']=='classified' for e in reference)
        predicted = sum(e['predicted_class']==c for e in rows)
        fp = predicted-tp
        fn = len(reference)-tp
        precision = tp/predicted if predicted else 0.0
        recall = tp/len(reference) if reference else 0.0
        eligible = [e for e in reference if e['reference_window_complete']]
        classes[c] = {'tp':tp,'fp':fp,'fn':fn,'reference':len(reference),'predicted':predicted,
                      'precision':precision,'recall':recall,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
                      'false_positives_per_hour':fp/(seconds/3600) if seconds else None,
                      'eligible_reference':len(eligible), 'eligible_recall':tp/len(eligible) if eligible else 0.0,
                      'losses': dict(Counter(e['status'] if e['status']!='classified' else 'misclassified'
                                            for e in reference if not(e['status']=='classified' and e['predicted_class']==c))),
                      'rejection_reasons':dict(Counter(r for e in reference if e['status']=='rejected' for r in e['quality_reasons']))}
    classifiable = [e for e in rows if e['quality_status'] in ('usable','unusable')]
    accepted = sum(e['quality_status']=='usable' for e in classifiable)
    return {'signal_seconds':seconds, 'class_order':list(CLASSES), 'classes':classes,
            'confusion_classified_only':matrix.tolist(), 'status_counts':dict(status),
            'accepted_window_coverage':accepted/len(classifiable) if classifiable else None,
            'quality_assessed_windows':len(classifiable),'quality_accepted_windows':accepted,
            'quality_rejected_windows':len(classifiable)-accepted,
            'quality_rejection_reasons':dict(Counter(r for e in rows if e['quality_status']=='unusable' for r in e['quality_reasons'])),
            'false_positive_policy':'predicted class on excluded annotations, boundaries, and unmatched detections counts as FP',
            'recall_denominator':'all mapped reference beats, including boundaries, missed peaks and rejected windows'}


def summarize(output, metadata):
    output=Path(output)
    rows, records, qrs_rows = [],[],[]
    for path in sorted((output/'records').glob('*.json')):
        r=json.loads(path.read_text(encoding='utf-8'))
        rows.extend(r['events'])
        records.append({'record':r['record'], **r['metrics']})
        if r.get('qrs_150ms'):qrs_rows.append(r['qrs_150ms'])
    result = metrics(rows, sum(r['signal_seconds'] for r in records))
    result.update({'completed_records':[r['record'] for r in records],
                   'complete':set(r['record'] for r in records)==set(metadata['records']), 'metadata':metadata})
    if qrs_rows:
        totals={key:sum(r[key] for r in qrs_rows) for key in ('reference','detected','matched')}
        errors=[abs(e['timing_error_ms']) for e in rows if e['timing_error_ms'] is not None]
        result['qrs_150ms']={**totals,'sensitivity':totals['matched']/max(totals['reference'],1),
                            'precision':totals['matched']/max(totals['detected'],1),
                            'f1':2*totals['matched']/max(totals['reference']+totals['detected'],1),
                            'median_abs_error_ms':float(np.median(errors)) if errors else None}
    atomic_json(output/'summary.json',result)
    atomic_json(output/'aggregate_metrics.json',result)
    atomic_json(output/'per_record_metrics.json',records)
    csv_rows(output/'events.csv', rows)
    csv_rows(output/'per_record_metrics.csv', [dict(record=r['record'],signal_seconds=r['signal_seconds'], class_name=c, **v)
                                            for r in records for c,v in r['classes'].items()])
    return result
