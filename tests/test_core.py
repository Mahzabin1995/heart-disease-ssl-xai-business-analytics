import tempfile
import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd
from heartssl.data import (FEATURES,CONT,CATS,synthetic,validate,split_data,
                            mixed_smote,load_csv,deduplicate,fingerprint)
from heartssl.metrics import evaluate,select_threshold,bootstrap
from heartssl.business import risk_groups,compare_policies,market_scenario,sensitivity
from heartssl.baselines import train_models
from heartssl.eda import statistics,subgroups
from heartssl.run import main

class DataTests(unittest.TestCase):
    def setUp(self):
        self.df=synthetic(180,7)
    def test_csv_and_headers(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"heart.csv"
            self.df.rename(columns={"chest_pain_type":"chest pain type","resting_bp_s":"resting bp s",
                "st_slope":"ST slope"}).to_csv(p,index=False)
            self.assertEqual(list(load_csv(p)),[*FEATURES,"target"])
            self.assertEqual(len(fingerprint(p)),64)
    def test_reject_missing_or_bad(self):
        with self.assertRaises(ValueError): validate(self.df.drop(columns=["target"]))
        for col,value in [("sex",4),("target",2),("age",np.nan),("resting_bp_s",-1)]:
            bad=self.df.copy(); bad.loc[0,col]=value
            with self.assertRaises(ValueError): validate(bad)
    def test_duplicate(self):
        df=pd.concat([self.df,self.df.iloc[:1]],ignore_index=True)
        self.assertEqual(len(deduplicate(df)),len(self.df))
        df.loc[len(df)-1,"target"]=1-df.loc[len(df)-1,"target"]
        with self.assertRaises(ValueError): deduplicate(df)
    def test_split_and_scaler(self):
        s=split_data(self.df,7)
        self.assertEqual(len(s.train)+len(s.val)+len(s.test),len(self.df))
        self.assertTrue(set(s.train.index).isdisjoint(s.test.index))
        self.assertTrue(set(s.val.index).isdisjoint(s.test.index))
        np.testing.assert_allclose(s.scaler.mean_,s.train.loc[:,FEATURES].to_numpy()[:,CONT].mean(axis=0))
        x,y=s.xy("train")
        np.testing.assert_allclose(x[:,CONT].mean(0),0,atol=1e-5)
        for i,codes in CATS.items(): self.assertTrue(np.isin(x[:,i],codes).all())
        with self.assertRaises(ValueError): s.xy("unknown")
    def test_smote(self):
        x,y=split_data(self.df).xy("train")
        a,b=mixed_smote(x,y)
        self.assertEqual(np.bincount(b)[0],np.bincount(b)[1])
        np.testing.assert_array_equal(a[:len(x)],x)
        for i,codes in CATS.items(): self.assertTrue(np.isin(a[:,i],codes).all())

class AnalysisTests(unittest.TestCase):
    def test_perfect_and_invalid(self):
        y=np.array([0,0,1,1]); p=np.array([.1,.2,.8,.9])
        m=evaluate(y,p)
        for key in ["accuracy","precision","recall","f1","roc_auc","mcc","specificity"]:
            self.assertEqual(m[key],1)
        self.assertAlmostEqual(m["brier"],.025)
        self.assertEqual(select_threshold(y,p),.5)
        self.assertEqual(bootstrap(y,p,n=10)["roc_auc"],[1,1])
        with self.assertRaises(ValueError): evaluate(y,[.1,.2,1.5,.9])
    def test_economics(self):
        y=[0,0,1,1]; p=[.1,.6,.9,.8]
        r=compare_policies(y,p,.75,screen_cost=100,benefit_per_detected_case=500,
                           followup_cost=50,screen_sensitivity=1)
        self.assertEqual(list(r.screened),[4,2])
        self.assertEqual(list(r.expected_detected),[2,2])
        self.assertEqual(list(r.net_benefit),[500,700])
        self.assertAlmostEqual(r.iloc[1].roi_pct,100*700/300)
        self.assertEqual(len(sensitivity(y,p,.75)),18)
        self.assertEqual(risk_groups(y,p).n.sum(),4)
        self.assertEqual(market_scenario(1000,.2,.5,50),5000)
        with self.assertRaises(ValueError): market_scenario(1000,2,.5,50)
    def test_eda_baselines(self):
        s=split_data(synthetic(180,6)); stat=statistics(s.train)
        self.assertEqual(len(stat),11)
        self.assertTrue(stat.p_bonferroni.between(0,1).all())
        self.assertTrue(len(subgroups(s.train))>=2)
        x,y=s.xy("train"); xt,_=s.xy("test")
        for model in train_models(x,y).values():
            p=model.predict_proba(xt)[:,1]
            self.assertTrue(((p>=0)&(p<=1)).all())

class IntegrationTests(unittest.TestCase):
    def test_offline_cli(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"run"
            main(["--synthetic","--model","baselines","--output",str(out),"--bootstrap","5"])
            self.assertTrue((out/"roc_pr.png").is_file())
            self.assertEqual(len(pd.read_csv(out/"metrics.csv")),6)
            manifest=json.loads((out/"manifest.json").read_text())
            self.assertIn("SYNTHETIC",manifest["dataset"])
            self.assertEqual(json.loads((out/"complete.json").read_text())["status"],"completed")
            with self.assertRaises(FileExistsError):
                main(["--synthetic","--model","baselines","--output",str(out),"--bootstrap","5"])
