# fit E^2 = m^2 + c^2 * Efree^2 from k1,k2 (two points, exact solve) with MC error propagation
import numpy as np
f1,f2=0.5149,0.9825
D={0.52:(0.5910,0.0040,1.0731,0.0125),0.55:(0.5750,0.0059,1.0453,0.0097),0.60:(0.5563,0.0078,1.0225,0.0112),
   0.65:(0.5391,0.0066,1.0093,0.0094),0.70:(0.5376,0.0084,1.0075,0.0120),0.80:(0.5319,0.0080,0.9977,0.0091),1.00:(0.5149,0.0065,0.9866,0.0115)}
rng=np.random.default_rng(1)
for b,(e1,s1,e2,s2) in D.items():
    E1=rng.normal(e1,s1,20000);E2=rng.normal(e2,s2,20000)
    c2=(E2**2-E1**2)/(f2**2-f1**2); m2=E1**2-c2*f1**2
    dr=(e1/f1-e2/f2); sd=np.hypot(s1/f1,s2/f2)
    print(f"b {b:.2f} r1-r2 {dr:+.4f}±{sd:.4f} ({dr/sd:+.1f}σ) | c {np.sqrt(c2).mean():.4f}±{np.sqrt(c2).std():.4f} | m^2 {m2.mean():+.4f}±{m2.std():.4f}")
