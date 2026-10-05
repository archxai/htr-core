import argparse,asyncio
from pathlib import Path
from htr_core.config import LANGUAGE_MAP
from htr_core.service import HTRService
async def run(a):
 s=HTRService(a.lang,a.device,a.mode);await s.start()
 try:
  p=Path(a.input);files=[p] if p.is_file() else [x for x in p.rglob('*') if x.suffix.lower() in {'.jpg','.jpeg','.png','.tif','.tiff','.bmp'}]
  for f in files:print(f,await s.process_image(f,a.doc_type,a.alternative,not a.no_merge,a.rerun))
 finally:await s.stop()
def main():
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--lang',choices=sorted(LANGUAGE_MAP),default='finnish');p.add_argument('--mode',choices=['Fast','Balanced','Accurate'],default='Balanced');p.add_argument('--device');p.add_argument('--doc-type',default='Historical_Manuscript');p.add_argument('--rerun',action='store_true');p.add_argument('--alternative',action='store_true');p.add_argument('--no-merge',action='store_true');asyncio.run(run(p.parse_args()))
if __name__=='__main__':main()
