from perturb import *
if __name__=='__main__':
    trials.batch(trials.ns,['base','old','strict_signed'],[.25,.75])
    trials.batch([n for n in trials.ns if n not in trials.cars],['base','old','strict_signed'],[0.],[-.5,.5])
