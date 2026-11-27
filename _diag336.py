import config  # local paths (see config.py)
import numpy as np

d = np.load(str(config.WORK_DIR / "full-model-prefill-336.npz"))
print('keys:', sorted(d.files))
for k in sorted(d.files):
    a = d[k]
    print(k, a.shape, a.dtype)
ids = d['ids']
print('ids len:', len(ids), 'first/last:', int(ids[0]), int(ids[-1]))
vh, rh = d['vk_hidden'], d['ref_hidden']
print('hidden max_abs:', float(np.abs(vh.astype(np.float64)-rh.astype(np.float64)).max()))
for i, li in enumerate(d['sampled_layers']):
    vs, rs = d['vk_sampled'][i], d['ref_sampled'][i]
    print(f'sampled L{int(li)} max_abs:', float(np.abs(vs.astype(np.float64)-rs.astype(np.float64)).max()))
vp, vi = d['vk_top256_probs'], d['vk_top256_idx']
rp, ri = d['ref_top256_probs'], d['ref_top256_idx']
print('top256 idx overlap last-pos:', len(set(vi.tolist()) & set(ri.tolist())), '/256')
print('top256 probs max_abs diff:', float(np.abs(vp.astype(np.float64)-rp.astype(np.float64)).max()))
print('vk top1 idx/prob:', int(vi[0]), float(vp[0]), 'top2 prob:', float(vp[1]), 'gap:', float(vp[0]-vp[1]))
print('ref top1 idx/prob:', int(ri[0]), float(rp[0]), 'top2 prob:', float(rp[1]), 'gap:', float(rp[0]-rp[1]))
print('top1 prob diff vk-ref:', float(vp[0]-rp[0]))
# rank of ref top1 inside vk top256 and vice versa
print('ref-top1 rank in vk:', int(np.where(vi == ri[0])[0][0]) if ri[0] in vi else -1)
print('vk-top1 rank in ref:', int(np.where(ri == vi[0])[0][0]) if vi[0] in ri else -1)
