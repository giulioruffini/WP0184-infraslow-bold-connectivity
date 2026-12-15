"""An analytic check of the mean derivative at a strongly driven thalamus."""
from check_balance import np, feedback, TH


def verify():
    rng=np.random.default_rng(430912)
    # This analytic signal includes co- and counter-rotating components.
    # Dropping the conjugate column must fail for this test.
    t=np.arange(4096)/4096.
    z=np.exp(2j*np.pi*40*t)
    f=z+.38j*z.conj()-.17*np.exp(2j*np.pi*24*t)
    c=np.zeros(82,complex)
    c[TH]=[-.17-.33j,-.2+.49j]
    params=dict(c=c)
    waves=np.array([f,(.7+.3j)*f])
    rows=np.stack([(n+1)*waves for n in range(8)])
    trial=dict(mean_power=(np.abs(rows)**2).mean(-1),second_moment=(rows**2).mean(-1))
    errors=[]
    for j in range(8):
        a,b=feedback(params,trial,j)
        keep=np.arange(8)!=j
        z=rows[keep]
        assert np.all(abs(b[TH])>.01) and np.all(abs(a[TH])>.01)
        assert np.all(a[np.setdiff1d(np.arange(82),TH)]==0)
        changed={k:q.copy() for k,q in trial.items()}
        for p in changed.values():
            p[j]=1e6
        np.testing.assert_array_equal(feedback(params,changed,j),[a,b])
        for x in [1.,1j,*[rng.normal()+1j*rng.normal() for n in range(3)]]:
            # Central differences at two step sizes cancel the h^2 term
            # exactly for a cubic polynomial. This independently tests the
            # complex derivative and both columns of the real representation.
            def average(v):
                return c[TH]*np.mean(v**2*v.conj(),axis=(0,2))
            def cd(h):
                return (average(z+h*x)-average(z-h*x))/(2*h)
            deriv=(4*cd(.5)-cd(1.))/3
            block=(a[TH]+b[TH])*x.real+1j*(a[TH]-b[TH])*x.imag
            errors.append(np.max(np.abs(deriv-block)))
            np.testing.assert_allclose(deriv,block,rtol=1.e-13,atol=2.e-13)
    print("All feedback columns and leave-one-run-out tests passed. Maximum difference",max(errors))


if __name__=="__main__":
    verify()
