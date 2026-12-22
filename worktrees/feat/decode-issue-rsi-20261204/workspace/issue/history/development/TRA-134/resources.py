"""Extract AMD compiler resource remarks for the dispatch paths measured by TRA-134."""
import csv
from pathlib import Path
import sys

keys = ('SGPRs','VGPRs','ScratchSize [bytes/lane]','SGPRs Spill','VGPRs Spill','Occupancy [waves/SIMD]')
writer = csv.writer(sys.stdout)
writer.writerow(('variant','unit','symbol',*keys))
for variant, directory in [('base','oracle/'),('opt','')]:
    for unit, location in [('flash', 'build_flashmla/'+directory+'model1_h64.compile.log'),
                           ('fp4', 'build_lightop/'+directory+'fp4.compile.log'),
                           ('topk', 'build_lightop/'+directory+'topk.compile.log')]:
        records = {}
        name = None
        for line in Path(location).read_text().splitlines():
            if 'remark:' not in line:
                continue
            field = line.split('remark:',1)[1].split(' [-Rpass',1)[0].strip()
            if field.startswith('Function Name: '):
                name = field.split(': ',1)[1]
                records[name] = {}
            elif name and ': ' in field:
                k,v = field.split(': ',1)
                records[name][k.replace('TotalSGPRs','SGPRs')] = v
        for name, values in records.items():
            if any(part in name for part in ('flash_fwd_fixed_splitkv','flash_sq6_shared_kv',
                       'fp4_paged_logits_req6','fp4_paged_logits_metadata','fast_topk512_')):
                writer.writerow((variant,unit,name,*(values[k] for k in keys)))
