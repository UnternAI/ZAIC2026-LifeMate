import unittest
import score_student_strict as score

STOP={'gold':{},'catalog':CAT}


def row(text,finish='stop',**kw):return {'output':text,'finish':finish,**kw}
class CompletionIntegrityTests(unittest.TestCase):
 def test_transport_failures_cannot_pass_stop(self):
  for finish in ['error',None,'length','cancelled']:
   with self.subTest(finish=finish):self.assertFalse(score.judge(STOP,row('',finish)))
 def test_blank_or_eos_only_cannot_pass_stop(self):
  for text in ['', '  ', '<|im_end|>', '<think>nothing</think>']:
   with self.subTest(text=text):self.assertFalse(score.judge(STOP,row(text)))
if __name__=='__main__':unittest.main()
