# Quick Example

First, import clj-gensim and create a small corpus of nine documents and twelve features:

```
(require '[clj-gensim.protocols :refer :all])
(require '[clj-gensim.models.tfidf-model :refer (tfidf-model)])
(require '[clj-gensim.models.norm-model :refer (norm-model)])
(require '[clj-gensim.similarities.cosine-similarity :refer (cosine-similarity)])

(def c (corpus [[[0, 1.0], [1, 1.0], [2, 1.0]],
                [[2, 1.0], [3, 1.0], [4, 1.0], [5, 1.0], [6, 1.0], [8, 1.0]],
                [[1, 1.0], [3, 1.0], [4, 1.0], [7, 1.0]],
                [[0, 1.0], [4, 2.0], [7, 1.0]],
                [[3, 1.0], [5, 1.0], [6, 1.0]],
                [[9, 1.0]],
                [[9, 1.0], [10, 1.0]],
                [[9, 1.0], [10, 1.0], [11, 1.0]],
                [[8, 1.0], [10, 1.0], [11, 1.0]]]))
=> c
```

As in gensim a corpus is simply an object containing documents represented as sparse vectors. In this case we’re using a list of list of token counts. 

Next, let’s initialise a transformation:
```
(def tfidf (tfidf-model c))
=> tfidf
```

The transformation can be applied to a document:
```
(def doc (document c [[0 1] [4 1]]))
(tfidf doc)
=> #vectorz/vector [1.5040773967762742,0.0,0.0,0.0,1.0986122886681098,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
```

Or it can be applied to an entire corpus:
```
(tfidf c)
=> #vectorz/matrix 
   [[1.5040773967762742,1.5040773967762742,1.5040773967762742,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
    [0.0,0.0,1.5040773967762742,1.0986122886681098,1.0986122886681098,1.5040773967762742,1.5040773967762742,0.0,1.5040773967762742,0.0,0.0,0.0],
    [0.0,1.5040773967762742,0.0,1.0986122886681098,1.0986122886681098,0.0,0.0,1.5040773967762742,0.0,0.0,0.0,0.0],
    [1.5040773967762742,0.0,0.0,0.0,2.1972245773362196,0.0,0.0,1.5040773967762742,0.0,0.0,0.0,0.0],
    [0.0,0.0,0.0,1.0986122886681098,0.0,1.5040773967762742,1.5040773967762742,0.0,0.0,0.0,0.0,0.0],
    [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0986122886681098,0.0,0.0],
    [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0986122886681098,1.0986122886681098,0.0],
    [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0986122886681098,1.0986122886681098,1.5040773967762742],
    [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.5040773967762742,0.0,1.0986122886681098,1.5040773967762742]]
```

Transformations can be chained:
```
(def normalize (norm-model))
(normalize (tfidf doc))
=> #vectorz/vector [0.8075244024440723,0.0,0.0,0.0,0.5898341626740045,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
```

Finally, let's create a cosine similarity index
```
(def csim (cosine-similarity (normalize (tfidf c))))
(csim (normalize doc))
=> ([0 #vectorz/scalar 0.408248290463863]
    [1 #vectorz/scalar 0.22944697268307623]
    [2 #vectorz/scalar 0.2949170813370022]
    [3 #vectorz/scalar 0.8558161106516935]
    [4 #vectorz/scalar 0.0]
    [5 #vectorz/scalar 0.0]
    [6 #vectorz/scalar 0.0]
    [7 #vectorz/scalar 0.0]
    [8 #vectorz/scalar 0.0])
```
