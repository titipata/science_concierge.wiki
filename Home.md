# Science Concierge
###A fast content-based recommendation system for scientific publications

<p><sup>1</sup>Titipat Achakulvisut, <sup>1,2</sup>Daniel E. Acuna, <sup>3</sup>Tulakan Ruangrong, <sup>1,2</sup>Konrad Kording</p>
<p><sup>1</sup>Northwestern University, <sup>2</sup>Rehabilitation Institute of Chicago, <sup>3</sup>Mahidol University</p>

Finding relevant publications or presentations matters to scientists who have to cope with exponentially increasing numbers of published papers. Algorithms can help with this task, similarly to how they help for music, movie, or product recommendations. However, we know little about the performance of these algorithms with scholarly material. Here, we develop an algorithm, and an accompanying Python library, that implements a recommendation system based on the content of voted relevant and irrelevant articles. The algorithm has as design principles the ability to rapidly adapt to new content, provide near-real time suggestions, and be open source. We tested the library on 15K posters from the Society of Neuroscience Conference 2015. We viewed human curated topics assignments as inducing a noisy similarity metric and optimized our algorithm to produce a similarity metric that maximally correlated with human-based similarity . We show that our algorithm significantly outperformed suggestions based on keywords.  The work presented here promises to make the exploration of scholarly material faster and more accurate.

## Work flow

Here we represent workflow of Science Concierge. We can provide only list of abstracts. Then, we can obtain tf-idf matrix and LSA representation of each abstracts.

<a href="url"><img src="https://raw.githubusercontent.com/titipata/science_concierge/master/article/figures/algorithm_flow.png" align="center" width="500px" ></a>

```python
import numpy as np
import pandas as pd
import science_concierge as sc

pubmed_df = pd.read_pickle('data/pubmed_example.pickle') # assuming example data is downloaded
abstracts = list(pubmed_df.abstract)
abstracts_preprocess = map(lambda abstract: sc.preprocess(abstract), abstracts) # stemming string
tfidf_matrix = sc.tfidf_vectorizer(abstracts_preprocess) # convert to tf-idf matrix
poster_vect = sc.svd_vectorizer(tfidf_matrix, n_components=200, n_iter=150)
```

We found that representing abstract in topic space (in this case LSA space) does a very good job when we recommend relevant abstracts. We tested the recommendation based on nearest neighbor with actual human curated topic. Here is the 

```
nbrs_model = sc.build_nearest_neighbors(poster_vect)
all_distances, all_posters_index = sc.get_schedule_rocchio(nbrs_model, poster_vect, like_posters=[10], dislike_posters=[])
```

## Results

We implicitly assume that a random attendee would be highly interested in one topic only and not interested in others. This means that users would tend to like poster from the same area. While this assumption may not be accurate for a large number of attendees, we believe it captures the intention behind the classification of topics in this particular SfN conference. To measure the quality of suggestions, then, we ask the system to suggest ten posters based on a set of "liked" posters from a particular topic. For each of the suggestions, we compute the distance between its topic and the topic of the liked posters, using as distance measure the lowest common ancestor in the topic tree.


### Number of components for LSA

### Weight of relevant and non-relevant documents for Rocchio algorithm

### Algorithm comparison