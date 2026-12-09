import unittest
import numpy as np
from workbench import confidence_policy, policy_metrics

class ConfidencePolicyTests(unittest.TestCase):
    def test_policy_cannot_use_a_high_coverage_threshold_with_too_many_errors(self):
        p=np.array([[.99,.01],[.8,.2],[.45,.55],[.6,.4]])
        labels=np.array([0,0,0,1])
        threshold=confidence_policy(p,labels,target_error=0)
        self.assertGreater(threshold,.6)
        score=policy_metrics(p,labels,threshold)
        self.assertEqual(score["accepted_error_pct"],0)
        self.assertEqual(score["accepted"],2)

    def test_no_acceptable_policy_requests_review_for_everything(self):
        p=np.array([[.9,.1],[.2,.8]])
        threshold=confidence_policy(p,np.array([1,0]),target_error=0)
        score=policy_metrics(p,np.array([1,0]),threshold)
        self.assertEqual(score["accepted"],0)
        self.assertIsNone(score["accepted_error_pct"])

    def test_coverage_and_accepted_error_have_different_denominators(self):
        score=policy_metrics(np.array([[.99,.01],[.6,.4],[.1,.9],[.5,.5]]),np.array([0,1,0,1]),.8)
        self.assertEqual(score["coverage_pct"],50)
        self.assertEqual(score["accepted_error_pct"],50)

if __name__=="__main__":unittest.main()
