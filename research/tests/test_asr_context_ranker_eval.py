import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modules.asr.context_ranker import RankerScores, render_pairs
from modules.asr.model_hotwords import EntitySpan, ModelHotwordSelector
from scripts import asr_context_ranker_eval as evaluator


class FakeExtractor:
    ranked = False
    calls = 0

    def __init__(self, asset):
        self.asset = asset


    def model_receipts(self):
        return dict(files=[dict(file=str(self.asset), sha256=evaluator.sha(self.asset))])


class FakeRanker:
    def __init__(self, asset):
        self.asset = asset

    def score(self, pairs):
        values = []
        for pair in pairs:
            candidate = json.loads(pair.document)["candidate"]
            values.append(.9 if f"focus={candidate};" in pair.query else .1)
        return RankerScores(tuple(values), dict(token_counts=[1]*len(values), truncated=False,
            model_input_hashes=[evaluator.hashlib.sha256(evaluator.canonical(asdict(p)).encode()).hexdigest() for p in pairs]))

    def settings(self):
        return dict(backend="fake", fixture_only=True)

    def model_receipts(self):
        return dict(files=[dict(file=str(self.asset), sha256=evaluator.sha(self.asset))])


class EvaluatorTests(unittest.TestCase):

    def tearDown(self):
        self.source_patch.stop()
        for p in self.patches:
            p.stop()
        self.temp.cleanup()


    def inventory(self,rows):
        return dict(lineages=sorted({r["lineage_id"] for r in rows}),domains=sorted({r["domain"] for r in rows}),
                    template_families=sorted({r["template_family"] for r in rows}),entities=[])

    def prepare(self,budget=True):
        return evaluator.prepare(self.manifest_path,self.config_path,self.out,self.budget_path if budget else None)

    def objects(self,config,budget,arms):
        return ({e:FakeExtractor(self.asset) for e in {a.split("/")[0] for a in arms}},
                {r:FakeRanker(self.asset) for r in {a.split("/")[1] for a in arms}-{ "baseline"}})

    def run_dev(self):
        return evaluator.run_dev(self.out,object_factory=self.objects)


    def test_dev_never_opens_or_hashes_holdout_R7(self):
        real_sha, real_read = evaluator.sha, Path.read_text
        def guarded_sha(path):
            self.assertNotEqual(Path(path).resolve(),self.hold_path.resolve())
            return real_sha(path)
        def guarded_read(path,*args,**kwargs):
            self.assertNotEqual(path.resolve(),self.hold_path.resolve())
            return real_read(path,*args,**kwargs)
        with patch.object(evaluator,"sha",side_effect=guarded_sha),patch.object(Path,"read_text",guarded_read):
            self.prepare()
            report=self.run_dev()
        self.assertEqual(set(report["arms"]),set(evaluator.ARMS))
        self.assertEqual(len(report["legacy_control"]),len(self.dev))

    def test_group_leakage_is_rejected_R7(self):
        for group in ("lineages","domains","template_families","entities"):
            manifest=copy.deepcopy(self.manifest)
            manifest["split_inventory"]["dev"][group]=["shared"]
            manifest["split_inventory"]["holdout"][group]=["shared"]
            with self.subTest(group=group),self.assertRaises(evaluator.GateError):
                evaluator.validate_inventory(manifest,self.dev)

    def test_variants_require_base_same_lineage(self):
        rows=[row("a"),row("b")]
        rows[1]["base_case_id"]="a"
        with self.assertRaises(evaluator.GateError):
            evaluator.validate_rows(rows,"dev")
        rows[1]["lineage_id"]="a"
        evaluator.validate_rows(rows,"dev")
        rows[1]["split"]="holdout"
        with self.assertRaises(evaluator.GateError):
            evaluator.validate_rows(rows,"dev")


    def test_same_pool_extraction_once_per_case_and_extractor(self):
        objects=self.objects(self.config,self.budget,evaluator.ARMS)
        outputs=evaluator.evaluate(self.dev,self.config,self.budget,*objects,evaluator.ARMS)
        for extractor in objects[0].values():
            self.assertEqual(extractor.calls,len(self.dev))
        for name in ("underthesea","gliner"):
            for n in range(len(self.dev)):
                pools=[outputs[f"{name}/{arm}"][n]["pool_words"] for arm in ("baseline","qwen","bge")]
                self.assertEqual(pools[0],pools[1])
                self.assertEqual(pools[1],pools[2])


if __name__=="__main__":
    unittest.main()
