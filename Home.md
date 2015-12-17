# Science Concierge
###A fast content-based recommendation system for scientific publications

<p><sup>1</sup>Titipat Achakulvisut, <sup>1,2</sup>Daniel E. Acuna, <sup>3</sup>Tulakan Ruangrong, <sup>1,2</sup>Konrad Kording</p>
<p><sup>1</sup>Northwestern University, <sup>2</sup>Rehabilitation Institute of Chicago, <sup>3</sup>Mahidol University</p>

Finding relevant publications or presentations matters to scientists who have to cope with exponentially increasing numbers of published papers. Algorithms can help with this task, similarly to how they help for music, movie, or product recommendations. However, we know little about the performance of these algorithms with scholarly material. Here, we develop an algorithm, and an accompanying Python library, that implements a recommendation system based on the content of voted relevant and irrelevant articles. The algorithm has as design principles the ability to rapidly adapt to new content, provide near-real time suggestions, and be open source. We tested the library on 15K posters from the Society of Neuroscience Conference 2015. We viewed human curated topics assignments as inducing a noisy similarity metric and optimized our algorithm to produce a similarity metric that maximally correlated with human-based similarity . We show that our algorithm significantly outperformed suggestions based on keywords.  The work presented here promises to make the exploration of scholarly material faster and more accurate.

See or download the presentation [here](https://github.com/titipata/science_concierge/blob/master/presentation/pdf/Science%20Concierge.pdf)

## Work flow

Here we represent workflow of Science Concierge. We can provide only list of abstracts. Then, we can obtain tf-idf matrix and LSA representation of each abstracts.

<a href="url"><img src="https://raw.githubusercontent.com/titipata/science_concierge/master/article/figures/algorithm_flow.png" align="center" width="500px" ></a>

For section C, you can see all the topic presented in SfN from this [Wiki page]( https://github.com/titipata/science_concierge/wiki/Topic-in-SfN-2015)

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

We vary number of LSA components, randomly select one abstract/poster and then find average first 10 human curated topic distance. Below, we plot number of SVD components vs. performance of the algorithm to capture human curated topics.

<a href="url"><img src="https://raw.githubusercontent.com/titipata/science_concierge/master/presentation/images/performance_vs_components.png" align="center" width="400px" ></a>


### Weight of relevant and non-relevant documents for Rocchio algorithm

The experiment this time is done by liking one poster from a random topic and voting as non-relevant a poster from a different topic. We performed three experiments where we tested three distances of the non-relevant voted posters: distance 1 (1 subdivision away), distance 2 (in a difference subarea), and distance 3 (in a different area of study). The best combination of parameters for non-relevant posters that are away is `alpha=1.8` and `beta=0`. 

<a href="url"><img src="https://raw.githubusercontent.com/titipata/science_concierge/master/presentation/images/alpha_beta_relation_plot.png" align="center" width="800px" ></a>

### Algorithm comparison

**The more votes, the better.** We compare the performance of our algorithm against common alternatives. We do the following simulation to estimate their performances. For each run of a simulation, we pick a poster at random and vote it as relevant. Then, we ask the algorithm to suggest ten posters based on that vote. We compute the average distance in human curated topic space between the suggestions and the liked poster. We then vote for another poster randomly selected from the same human curated topic as the first poster. 

Suggestions using keywords perform significantly better than random suggestions and keywords. Moreover, we found that Science Concierge improves with votes significantly faster than the keyword model. See plot below.

<a href="url"><img src="https://raw.githubusercontent.com/titipata/science_concierge/master/presentation/images/performance_vs_votes.png" align="center" width="500px"></a>


**Relationship between human curated distance and topic distance induced by the keyword and Science Concierge models** 
Ideally, we want distances between documents induced by an algorithm to closely match the distances induced by human curated topics. We found that the Spearman rank correlation between these measures was significantly positive for both models (`p < 0.0001`) and that the correlation of the Science Concierge model (`rho=0.442`) was significantly higher than the correlation of the keyword model (`rho=0.164`), `p < 0.001`.

<a href="url"><img src="https://raw.githubusercontent.com/titipata/science_concierge/master/presentation/images/human_vs_topic_distance.png" align="center" width="500px" ></a>
