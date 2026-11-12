import contextlib
from dataclasses import asdict
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from modules.asr import GipConfig
from modules.asr import __main__ as cli
from modules.asr.model_hotwords import ModelHotwordSelector, configured_hotword_selector
from modules.asr.pipeline import transcriber_for_split
from hau_asr.bridge import HauASR


def fake_extractor():
    return SimpleNamespace(ranked=False,extract=lambda text: [])


CLI_REPORT = dict(sessions=1,turns=1,output_sha256='fake',repeat_first_session=True)


class SelectedDefaultTests(unittest.TestCase):
    def test_resolver_uses_stock_without_ranker_and_preserves_explicit_injection(self):
        fake=fake_extractor()
        with patch('modules.asr.model_hotwords.UndertheseaExtractor',return_value=fake) as make:
            selected=configured_hotword_selector()
            self.assertIs(selected.extractor,fake)
            self.assertIsNone(selected.ranker)
            self.assertIsNone(selected.threshold)
            self.assertIs(configured_hotword_selector(selected),selected)
            self.assertIsNone(configured_hotword_selector(method='legacy'))
            make.assert_called_once_with()
        with self.assertRaises(ValueError): configured_hotword_selector(selected,method='legacy')
        with self.assertRaises(ValueError): configured_hotword_selector(method='unknown')
        with patch('modules.asr.model_hotwords.UndertheseaExtractor',side_effect=ModuleNotFoundError('underthesea')):
            with self.assertRaises(ModuleNotFoundError): configured_hotword_selector()

    def test_cli_default_underthesea_and_explicit_legacy_keep_acoustic_options(self):
        for flags,policy in [([], 'model'),(['--hotword-policy','legacy'],'legacy')]:
            with self.subTest(policy=policy), patch.object(sys,'argv',CLI_ARGS+flags), \
                 patch('modules.asr.model_hotwords.UndertheseaExtractor',return_value=fake_extractor()) as ner, \
                 patch.object(cli,'ASRPipeline') as make, patch.object(cli,'run',return_value=CLI_REPORT), \
                 contextlib.redirect_stdout(io.StringIO()):
                cli.main()
            options=make.call_args.kwargs
            self.assertEqual(options['gip_config'].hotword_policy,policy)
            actual=asdict(options['gip_config']);actual['hotword_policy']='legacy'
            self.assertEqual(actual,asdict(GipConfig()))
            self.assertFalse(options['whisper_prompt'])
            self.assertIsNone(options['hotword_ner'])
            self.assertEqual(options['whisper_batch_size'],32)
            if policy=='model':
                self.assertIsInstance(options['hotword_selector'],ModelHotwordSelector)
                self.assertIsNone(options['hotword_selector'].ranker)
                ner.assert_called_once_with()
            else:
                self.assertIsNone(options['hotword_selector']);ner.assert_not_called()

    def test_cli_rejects_legacy_with_model_selector(self):
        with patch.object(sys,'argv',CLI_ARGS+['--hotword-policy','legacy','--model-selector','underthesea']), \
             patch('modules.asr.model_hotwords.UndertheseaExtractor') as ner, \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as failure: cli.main()
        self.assertEqual(failure.exception.code,2)
        ner.assert_not_called()


    def test_hau_safe_legacy_forwards_explicit_override_without_loading_ner(self):
        with patch('modules.asr.model_hotwords.UndertheseaExtractor') as ner, \
             patch('modules.asr.transcriber_for_split') as factory:
            HauASR(rule_safety=True,hotword_method='legacy').setup('synthetic')
        ner.assert_not_called()
        factory.assert_called_once_with('synthetic',rule_safety=True,hotword_method='legacy')
        with self.assertRaises(ValueError): HauASR(hotword_method='legacy',hotword_selector=object())


if __name__=='__main__': unittest.main()
