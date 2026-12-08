"""Regression tests for score denominators, schema edges, SQI and offline reports."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from events import align,atomic_json,metrics,summarize
from quality import assess
from analytics import generate


class PipelineTests(unittest.TestCase):
    def test_stage_losses_and_unmatched_false_positives(self):
        refs=np.array([50,200,400,600,800,1000,1200])
        symbols=np.array(['V','V','V','V','V','N','F'])
        peaks=np.array([50,201,601,801,1001,1201,1400])
        pred={50:2,201:2,601:4,801:0,1001:2,1201:2,1400:2}
        rows=align('100',refs,symbols,peaks,pred,1600,{601:['saturation']})
        score=metrics(rows,8)
        v=score['classes']['V']
        self.assertEqual(v['reference'],5)
        self.assertEqual(v['tp'],1)
        self.assertEqual(v['fn'],4)
        self.assertEqual(v['fp'],4) # boundary + N + excluded F + unmatched
        self.assertEqual(v['losses'],{'reference_boundary':1,'missed_peak':1,'rejected':1,'misclassified':1})
        self.assertEqual(v['rejection_reasons'],{'saturation':1})
        self.assertEqual(score['confusion_classified_only'][2][0],1)
        self.assertEqual(score['status_counts']['unmatched_detection'],1)
        self.assertAlmostEqual(v['false_positives_per_hour'],1800)

    def test_missing_reply_is_not_classification_error(self):
        rows=align('100',np.array([200]),np.array(['V']),np.array([200]),{},500)
        self.assertEqual(rows[0]['status'],'reply_missing')
        self.assertEqual(metrics(rows,2.5)['classes']['V']['losses'],{'reply_missing':1})

    def test_signal_rejections(self):
        raw=np.tile(np.arange(256,dtype=np.int16),(3,1))
        raw[0]=0;raw[1,:4]=32767
        accepted,reasons,_=assess(raw)
        self.assertEqual(accepted.tolist(),[False,False,True])
        self.assertIn('flatline',reasons[0]);self.assertIn('saturation',reasons[1])

    def test_atomic_partial_run_and_legacy_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            rows=align('100',np.array([200]),np.array(['V']),np.array([200]),{200:2},500)
            atomic_json(root/'records/100.json',{'record':'100','events':rows,'metrics':metrics(rows,2.5)})
            meta={'records':['100','200']}
            atomic_json(root/'metadata.json',meta)
            summary=summarize(root,meta)
            self.assertFalse(summary['complete'])
            generate(root,root/'report.html')
            text=(root/'report.html').read_text()
            self.assertIn('Waveform overlays unavailable',text)
            exported=json.loads((root/'report_exports/aggregate_metrics.json').read_text())
            self.assertEqual(exported['classes']['V']['tp'],1)
            atomic_json(root/'old.json',{'reference_peaks':{'confusion':[[1,0],[0,1]]}})
            generate(root/'old.json',root/'legacy.html')
            self.assertIn('old.json',(root/'legacy.html').read_text())


if __name__=='__main__':unittest.main()
