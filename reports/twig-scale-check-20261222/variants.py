import trials
from models import Motion
import sys
trials.Trial=Motion
if __name__=='__main__':
    trials.batch(trials.ns[::-1],sys.argv[1:] or ['free_old','free','parallel','two'])
