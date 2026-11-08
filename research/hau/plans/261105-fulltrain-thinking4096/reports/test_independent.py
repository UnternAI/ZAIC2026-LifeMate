import json, socket, tempfile, threading, time, unittest
from pathlib import Path
from unittest.mock import patch


class Independent(unittest.TestCase):
 def bodies(self,n):return [{'key':f'invented_{i}','body':{'i':i}} for i in range(n)]
 def client(self,mode='good'):
  class C:
   calls=0;active=0;peak=0; lock=threading.Lock()
  return C()
 def test_three_unknown_halt_durable(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);c=self.client('unknown');self.execute(p,c,21);calls=c.calls;self.execute(p,c,21);self.assertEqual(c.calls,calls);self.assertLessEqual(calls,6)
 def test_lock(self):
  with tempfile.TemporaryDirectory() as td:
   with r.run_lock(Path(td)):
    with self.assertRaises(RuntimeError):self.execute(Path(td),self.client(),3)
 def test_summary_malformed_candidates_are_failures(self):
  for value in ([],None,{'choices':[None]}, {'choices':[{'message':None}]}):
   self.assertEqual(s.audit_summary('invented',encode(value),{},len)['status'],'failed')

if __name__=='__main__':unittest.main()
