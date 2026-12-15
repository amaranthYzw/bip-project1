import unittest
import numpy as np
from src.evaluation import metrics
from src.pipeline import predict
from src.io import load_config
from src.morphology import extract_features
from pathlib import Path

class CoreTests(unittest.TestCase):
    def test_aji_merge(self):
        g=np.array([[1,1,2,2],[0,0,0,0]])
        p=np.array([[9,9,9,9],[0,0,0,0]])
        m=metrics(g,p)
        self.assertEqual(m["dice"],1.)
        self.assertEqual(m["aji"],.5)
        self.assertEqual(m["count_error"],1)
    def test_empty(self):
        z=np.zeros((4,4),int)
        self.assertEqual(metrics(z,z)["aji"],1.)
        self.assertEqual(metrics(z,z)["dice"],1.)
        self.assertEqual(metrics(z,np.ones_like(z))["aji"],0.)
    def test_pipeline(self):
        cfg=load_config(Path(__file__).resolve().parents[1]/"configs/baseline_v0.yaml")
        im=np.full((100,100,3),240,np.uint8)
        y,x=np.indices(im.shape[:2])
        im[(x-36)**2+(y-45)**2<15**2]=[55,35,90]
        im[(x-64)**2+(y-45)**2<15**2]=[55,35,90]
        labels=predict(im,cfg)
        self.assertEqual(labels.shape,(100,100))
        self.assertEqual(len(extract_features(labels)),len(np.unique(labels[labels>0])))
if __name__=="__main__":unittest.main()
