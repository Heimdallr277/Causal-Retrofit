# CausalRetrofit

**Network-aware causal inference and policy learning for residential energy retrofit programs**

A retrofit voucher rarely stays with the household that receives it. Neighbors ask how the heat pump performs, installers return to the same street, and a solar roof is visible to everyone who walks past. Program evaluations usually assume that one household's voucher cannot change another household's decision. This project asks what that assumption costs in three places: what a randomized pilot measures, how easily neighbors' correlated choices are mistaken for influence, and whom a fixed budget should reach.

No retrofit data are used. The empirical part reanalyzes a randomized weather-insurance experiment with rice farmers in China. All retrofit results come from simulated neighborhoods.

**[Interactive explorer](https://heimdallr277.github.io/Causal-Retrofit/)** · **[Technical report](https://heimdallr277.github.io/Causal-Retrofit/report.html)**

## Three kinds of evidence

| Evidence | Source | Question |
|---|---|---|
| **Empirical** | Randomized weather-insurance experiment of Cai, de Janvry and Sadoulet (2015), N = 1,378 | What does randomization identify, and what does an IV ratio add? |
| **Synthetic ground truth** | Two-stage structural causal model on five network topologies | Do estimators and designs recover their targets? |
| **Policy scenarios** | Targeting rules learned from a pilot, evaluated by exact simulation | Which rule achieves the most adoptions under a budget? |

The synthetic model has two spillover channels, advice from treated contacts and imitation of contacts who adopt, plus correlated adoption from homophily and shared shocks:

![Causal structure of the synthetic model](site/figures/fig01_causal_pathways.png)

## Findings

### 1. The experiment shows a spillover, but the IV ratio is fragile

Cai, de Janvry and Sadoulet (2015) randomized whether a Chinese village's first information sessions on weather insurance defaulted to "buy". Three days later, households in second-round sessions of those villages were **+9.3 pp (SE 3.0)** more likely to buy, while their own intensive session made no detectable difference (**+0.3 pp, SE 2.7**). The two-stage least squares estimate reported by Huntington-Klein (2021) is reproduced: **0.791 (SE 0.273), first stage 0.118 (SE 0.034), N = 1,378**. Its first stage is weak (**F = 11.7**): the Anderson-Rubin set **[0.33, 1.71]** excludes zero, the tF interval does not, and a direct effect of the default of **3.4 pp** would make the Anderson-Rubin set include zero.

![Effects identified by randomization and the IV ratio under three inference rules](site/figures/fig02_empirical_identification.png)

### 2. A pilot understates program impact

On five network topologies, a household-randomized pilot analyzed by difference in means recovers the direct effect: the maximum absolute bias is 0.30 pp across 45 settings. Read as program impact, the same number **understates incremental adoptions per voucher by 23-77%** when spillovers exist.

![Incremental adoptions per voucher split into the direct effect and spillovers, with pilot estimates](site/figures/fig06_s1_direct_vs_spillover.png)

Correlated adoption is easily mistaken for influence. With homophily and shared local shocks but no spillover, a naive peer regression finds influence in **34%** of neighborhoods, and an IV peer regression credits a pure advice spillover to contacts' adoption in **99.7%** of them.

![Rejection rates of five peer-effect analyses in four causal worlds](site/figures/fig09_s2_peer_effects.png)

### 3. Network-aware targeting achieves more adoptions

Learned from one pilot and applied to a new neighborhood, network-aware targeting yields **89.7 incremental adoptions, against 78.8 for CATE targeting (+14%)**, with 47.5 for random allocation and 112.8 for a full-information oracle (moderate spillovers, 10% budget). A matched model without spillover terms reaches 84.9, so modeling spillovers adds **4.8** of the 10.9 extra adoptions; that advantage falls to **0.2** when three quarters of network ties are unobserved. An equity weight on low-income households raises their share of incremental adoptions from **31% to 59% at a cost of 5.1%** of total adoptions. A conventional evaluation that ignores spillovers ranks CATE targeting first in 99.8% of replications.

![Policy values of eight targeting rules in five scenarios](site/figures/fig10_s3_policy_values.png)

## Methods

| Component | Methods |
|---|---|
| Causal framework | Potential outcomes under interference; finite-population estimands (EATE, overall effect, spillover on untreated); exposure mappings; two spillover channels and one non-causal source of correlation |
| Empirical identification | 2SLS with CR1 inference; closed-form Anderson-Rubin sets; tF critical values; exclusion sensitivity; leave-one-cluster-out; balance checks |
| Causal ML | Cross-fitted AIPW; T- and nested DR-learners; TOC, AUTOC and Qini within held-out folds; cluster bootstrap; Fisher randomization test |
| Interference | Linear exposure regression; Hájek exposure estimator; randomized saturation designs at three cluster resolutions |
| Policy learning | Greedy knapsack allocation with heterogeneous costs; network-aware, matched direct-effect, CATE, centrality, needs and response rules; missing-tie sensitivity; prioritarian equity weights; full-information oracle |

The [technical report](https://heimdallr277.github.io/Causal-Retrofit/report.html) has the full model, parameters and analysis.

## Reproduce

```bash
git clone https://github.com/Heimdallr277/Causal-Retrofit
cd Causal-Retrofit
pip install -e ".[empirical,dev]"
causalretrofit run all --quick   # smoke test
causalretrofit run all           # full experiments, about 15 minutes on two cores
causalretrofit build             # figures and explorer data in site/
pytest
```

| Experiment | Question |
|---|---|
| `empirical` | What does randomization identify in the insurance experiment, and what does the IV ratio add? |
| `e0` | Do the estimators recover the average effect without interference? |
| `s1` | What does a household-randomized pilot identify under interference? |
| `s2` | When do homophily and shared shocks look like peer effects? |
| `s3` | How do targeting rules compare under a fixed budget? |

## Data

The empirical sample is the second-round extract of Cai, de Janvry and Sadoulet (2015) in the [`causaldata`](https://pypi.org/project/causaldata/) package (v0.1.5).

## Limitations

The empirical case is an analogy for retrofit adoption; no energy data were analyzed. Synthetic and policy magnitudes depend on the assumed spillover strengths and functional forms.

## Citation and license

> Mu, X. *CausalRetrofit: Network-aware causal inference and policy learning for residential energy retrofit programs* [Computer software and technical report]. https://github.com/Heimdallr277/Causal-Retrofit

Code is released under the [MIT license](LICENSE); text and figures under CC BY 4.0.
