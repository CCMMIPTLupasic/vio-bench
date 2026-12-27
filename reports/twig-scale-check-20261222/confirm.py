from perturb import *
if __name__=='__main__':
    trials.batch(trials.ns,['strict_signed'])
    trials.batch(trials.cars,['strict_signed'],[0.],[-.5,.5])
