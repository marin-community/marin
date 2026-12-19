"""Non-training GB200 preflight for marin-community/marin#11785."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from experiments.belay_loop.radial_online import OnlineRun
import uuid

from experiments.belay_loop import speedrun_arm as arm
from experiments.grug.fast_track.radial_muonh import radial_muonh

def main():
    assert jax.default_backend() == "gpu" and jax.device_count() == 4
    run = OnlineRun("ra"+os.environ["LOOP_RUN_ID"]+uuid.uuid4().hex[:12], {"check":"GB200 config","seed":0})
    print("W&B preflight", run.url, flush=True)
    p = jnp.ones((2, 2, 2))
    tx = radial_muonh(optax.set_to_zero(), learning_rate=0.01, rho_weight_decay=0.1)
    s = jnp.array([2.4, -2.4]).reshape(2, 1, 1)
    st = tx.init(p)._replace(s=s)
    g = jnp.array([-1., 1.]).reshape(2, 1, 1)*p
    u, nxt = tx.update(g, st, p)
    expected = s * 0.999 - 0.01*jnp.sign(g[:, :1, :1])
    np.testing.assert_allclose(nxt.s, expected, atol=2e-6)
    np.testing.assert_allclose(p+u, p*jnp.exp(expected-s), atol=2e-6)
    for rung, steps, seed in [("speedrun",3030,0),("d512",10767,0),("d768",30389,0),("d1024",39210,0)]:
        v = 'nonsi-tld-hlw-'+rung
        _,opts=arm.ladder_label(v,1.,.05,.05,steps=steps,r0_mult=8**.5)
        opts,_=arm.elt_table_extras(opts,arm.air_table("air",steps,alpha_div=4.,cumulative_mult=1.05),steps)
        opts,_=arm.embed_lr_mult_extras(opts,4.)
        cfg,_=arm.build_config(v,seed,steps,run.id,arm.store()+'/check','d512' if rung=='speedrun' else rung,
                             (*opts,'radial_rho_weight_decay=0.1'),1)
        cfg=arm.fit_hardware(cfg,'GB200')
        arm.check_recipe_assumptions(cfg)
        opt=cfg.optimizer
        assert opt.radial_muonh=='nonsi' and not opt.radial_pin and opt.radial_rho_weight_decay==.1
        assert opt.embed_lr_mult==4 and cfg.trainer.save_checkpoints
        print("composed",rung,steps,seed,flush=True)
    arm.write_json(arm.store()+'/preflight.json',{'ok':True})
    assert arm.read_json(arm.store()+'/preflight.json')=={'ok':True}
    run.log({'checks_passed':1})
    url=run.url
    run.finish()
    Path(os.environ['LOOP_RUN_DIR'],'result.json').write_text(json.dumps(dict(metrics={'checks_passed':1},state_variables={},flags=[],tracking_url=url)))

if __name__ == "__main__":
    main()
