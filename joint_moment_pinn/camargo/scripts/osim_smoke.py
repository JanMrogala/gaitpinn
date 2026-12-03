import sys, time, numpy as np, opensim as osim
osim.Logger.setLevelString("Error")
m = osim.Model(sys.argv[1]); s = m.initSystem()
print("model:", m.getName(), "| nbodies", m.getBodySet().getSize(), "| ncoords", m.getCoordinateSet().getSize(), "| nmuscles", m.getMuscles().getSize(), "| total mass %.2f kg" % m.getTotalMass(s))
for b in m.getBodySet():
    I = b.get_inertia(); print(f"  body {b.getName():12s} m={b.getMass():7.3f}  com={[round(x,4) for x in b.get_mass_center().to_numpy()]} Ixx,Iyy,Izz={[round(I.get(i),4) for i in range(3)]}")
print("coords:", [c.getName() for c in m.getCoordinateSet()])
for j in m.getJointSet(): print(f"  joint {j.getName():14s} type={j.getConcreteClassName():12s} parent={j.getParentFrame().findBaseFrame().getName():10s} child={j.getChildFrame().findBaseFrame().getName()}")
# inverse-dynamics solver smoke test on default state with zero accelerations
m.setUseVisualizer(False); 
for mus in m.getMuscles(): mus.setAppliesForce(s, False)
m.realizeDynamics(s); solver = osim.InverseDynamicsSolver(m)
udot = osim.Vector(s.getNU(), 0.0); t0 = time.time()
for _ in range(50): tau = solver.solve(s, udot)
print("ID solve: %.3f ms/frame, nU=%d, tau[0:6]=%s" % ((time.time()-t0)/50*1e3, s.getNU(), [round(tau.get(i),3) for i in range(6)]))
