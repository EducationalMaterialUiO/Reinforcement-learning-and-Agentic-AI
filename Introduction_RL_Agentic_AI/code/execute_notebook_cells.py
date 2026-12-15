"""Execute this pure-Python notebook sequentially without a Jupyter server.

This transparent runner is supplied because the build environment has no
ipykernel. It runs actual cells, captures stdout and Matplotlib figures, and
records its execution method. It does not fabricate outputs or execute magic.
"""
from pathlib import Path
import base64
import contextlib
import hashlib
import io
import json
import os
import platform
import time
import traceback

os.environ.setdefault('MPLCONFIGDIR','/tmp/fys4425_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
source=root/'notebooks/PPO_oscillator_input.ipynb'
out=root/'notebooks/PPO_oscillator.ipynb'
nb=json.loads(source.read_text())
os.chdir(root/'notebooks')
namespace={'__name__':'__notebook__'}
counter=0; start=time.time()
for cell in nb['cells']:
    if cell['cell_type']!='code': continue
    counter+=1; stream=io.StringIO(); images=[]
    def capture_show(*args,**kwargs):
        for num in plt.get_fignums():
            fig=plt.figure(num);buf=io.BytesIO();fig.savefig(buf,format='png',dpi=120,bbox_inches='tight')
            images.append(base64.b64encode(buf.getvalue()).decode())
            plt.close(fig)
    plt.show=capture_show
    with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        exec(compile(''.join(cell['source']),f'<notebook cell {counter}>','exec'),namespace)
    outputs=[]
    if stream.getvalue(): outputs.append(dict(output_type='stream',name='stdout',text=stream.getvalue().splitlines(keepends=True)))
    for data in images: outputs.append(dict(output_type='display_data',metadata={},data={'image/png':data,'text/plain':['Matplotlib figure']}))
    cell['outputs']=outputs;cell['execution_count']=counter
    print(f'Executed cell {counter}',flush=True)
nb['metadata']['execution']={'method':'Sequential pure-Python cells in a fresh process; no Jupyter kernel',
    'python':platform.python_version(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'elapsed_seconds':time.time()-start,'cells_executed':counter}
out.write_text(json.dumps(nb,indent=1))
print(out,flush=True)
