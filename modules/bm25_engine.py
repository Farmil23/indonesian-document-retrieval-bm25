# T-08: Okapi BM25 dari nol (math.log, collections.Counter)
import math
from collections import Counter

class OkapiBM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b

    def fit(self, dokumen_token):
        pass

    def idf(self, term):
        pass

    def skor(self, query_token):
        pass
