import numpy as np
from train import weights,score

def test_weights():
 assert weights(np.array([[0,0],[0,1],[1,0],[1,1]])).tolist()==[1,1,1,2]
def test_perfect():
 assert score([0,1],[0,1],[1,2])==1
