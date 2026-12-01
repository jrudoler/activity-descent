"""Reproduce the original seeded examples, saving their diagnostic histories."""
import ast,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
source_path=ROOT.parent/'analysis/generate_main_figures/run.py'
source=source_path.read_text()
functions=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.lineno<654]
ns={'np':np}
exec(compile(ast.Module(body=functions,type_ignores=[]),str(source_path),'exec'),ns)
for width in [8,48]:
    path=ROOT/'figures'/f'training_width_{width}.json'
    if path.exists():continue
    config=dict(width=width,depth=3,eta=.005,n_steps=3000,diag_every=30,network_seed=100,data_seed=200,sampling_seed=300)
    history,snapshot,_=ns['run_experiment'](**config)
    saved=json.loads((ROOT/'figures'/f'example_width_{width}.json').read_text())
    for key in ['actual_activity_change','kernel_prediction','diagonal_prediction','raw_negative_gradient','Phi']:
        np.testing.assert_allclose(snapshot[key],saved[key],rtol=1e-9,atol=1e-11)
    path.write_text(json.dumps(dict(history=history,config=config,source_sha256=hashlib.sha256(source.encode()).hexdigest()),indent=2)+'\n')
    print(f'Width {width}: history saved; final snapshot matches poster.',flush=True)
