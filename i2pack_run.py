"""Run an archived full Ours variant from the I2Pack working directory."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['seen','unseen'],required=True);p.add_argument('--model',choices=['gpt4o','gpt6'],default='gpt4o');p.add_argument('--case-start',type=int,default=0);p.add_argument('--cases',type=int,default=200);p.add_argument('--output',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 if a.case_start<0 or a.cases<1 or a.case_start+a.cases>200:p.error('This archive contains assets for cases 0..199 only')
 output=a.output.resolve()
 if output.exists():p.error('Use a new output CSV to avoid overwriting archived or existing results')
 output.parent.mkdir(parents=True,exist_ok=True)
 cmd=[sys.executable,'-u',str(ROOT/'i2pack_tree.py'),'--split',a.split,'--model',a.model,'--use_vlm','true','--buffer','3','--tree_topk','1','--network_candidates','400','--edge_d','3','--alpha','1.4','--record','true','--case_start',str(a.case_start),'--part_case',str(a.cases),'--output_csv',str(output)]
 if a.dry_run:print('cwd:',ROOT);print(' '.join(cmd));return
 raise SystemExit(subprocess.call(cmd,cwd=ROOT))
if __name__=='__main__':main()
