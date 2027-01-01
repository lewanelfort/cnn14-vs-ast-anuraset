# PANNs CNN14 versus Audio Spectrogram Transformer for Neotropical Anuran Passive Acoustic Monitoring: A Preregistered Frozen-Backbone Head-to-Head on AnuraSet

Lewan Reymond de Morais Elfort
Independent researcher, Macapá, AP, Brazil
ORCID: 0009-0006-9445-9024

## Abstract

Architecture comparisons in passive acoustic monitoring (PAM) often confound model family with dataset, split, pretraining scale and adaptation regime. We preregistered a controlled head-to-head between two AudioSet-pretrained systems, PANNs CNN14 and the Audio Spectrogram Transformer (AST), for Neotropical anuran PAM on AnuraSet. The protocol was registered publicly before test evaluation (OSF DOI: 10.17605/OSF.IO/XHVU4). We used a grouped site-date split (seed 4775; 1,122 training, 247 validation and 243 test one-minute recordings), 32 eligible species, frozen backbones, and two symmetric probe regimes: mean-pooled linear probing and a light attentive probe. Hyperparameters and decision thresholds were selected only on validation across three seeds, the test set was evaluated once, and uncertainty was estimated with a paired bootstrap over recordings (2,000 replicas). In the primary attentive-probe contrast, AST exceeded CNN14 by 0.1324 in class-mean average precision (cmAP; 95% CI 0.1056 to 0.1539), by 0.0704 in micro-mAP (0.0664 to 0.0748) and by 0.1222 in macro-F1 (0.0911 to 0.1391). The secondary linear-probe contrast was in the same direction (cmAP difference 0.1067, 95% CI 0.0777 to 0.1265). Per-species attentive AP differences were positive for all 32 eligible species. Attentive pooling nevertheless underperformed linear probing in both arms. These results support AST representations as substantially stronger than CNN14 representations under matched AudioSet pretraining and controlled frozen-backbone probing on this dataset, while not establishing a universal architecture ranking or an operational deployment recommendation.

Keywords: passive acoustic monitoring; bioacoustics; AnuraSet; Audio Spectrogram Transformer; PANNs; CNN14; preregistration; bootstrap

## 1. Introduction

Passive acoustic monitoring has become a central tool for biodiversity survey because autonomous recorders can sample vocal taxa continuously across sites and seasons. For anurans, whose calls are species-specific but often short, sparse and embedded in dense soundscapes, automated recognition is attractive and difficult. Deep learning systems now dominate this task, yet the evidence base for choosing among model families remains uneven. Convolutional neural networks (CNNs) became the default audio architecture early, supported by mature pretrained models such as PANNs (Kong et al., 2020) and by efficient inference. Audio Transformers arrived later and are often evaluated either as large foundation models or in benchmarks where pretraining data, adaptation method and evaluation split differ across systems.

This study was motivated by a systematic review of CNNs versus Audio Transformers for Neotropical PAM (Elfort, 2026, EcoEvoRxiv preprint DOI: 10.32942/X2VX12), which identified a specific gap: few comparisons hold dataset, split, pretraining source and adaptation regime constant while reporting uncertainty at the correct sampling unit. Without those controls, an apparent architecture effect may instead reflect easier test data, leakage across recordings from the same site and date, larger pretraining corpora, or a probe head that favors one representation geometry. Recent work reinforces both sides of this concern. Foundation-model benchmarks such as Perch 2.0 (van Merriënboer et al., 2025) ask how far large-scale bioacoustic pretraining can go, a different question from a matched-pretraining system comparison. Miron et al. (2026) showed that probing strategy can change encoder rankings in bioacoustics, with attentive probes improving transfer for Transformer models in their benchmarks. Site and date structure in field recordings further implies that random segment splits can overstate generalization.

We therefore asked a narrower, estimable question: under comparable AudioSet pretraining, identical grouped data splits and symmetric frozen-backbone probing, how do PANNs CNN14 (Kong et al., 2020) and AST (Gong et al., 2021) representations, both pretrained on AudioSet (Gemmeke et al., 2017), compare for multi-label anuran recognition on AnuraSet? The estimand is a system-level representation difference under controlled probing, not pure architecture in isolation. Residual asymmetries remain and are declared: AST carries ImageNet/ViT initialization (Dosovitskiy et al., 2021) before AudioSet training, the native front-ends differ (128 versus 64 mel bands), and frozen token temporal resolution differs (29 by 768 for AST versus 9 by 2048 for CNN14 over three seconds), which may favor short sparse calls. The design controls what can be controlled without destroying the identity of the two pretrained systems.

The protocol, split, eligibility rule, probe architectures, hyperparameter grid, metrics and bootstrap procedure were registered publicly before test evaluation. The primary contrast was AST minus CNN14 within the attentive probe. The secondary preregistered contrast was AST minus CNN14 within the linear probe. Reporting both regimes tests whether the conclusion depends on probe capacity, a concern raised directly by recent probing literature.

## 2. Methods

### 2.1 Dataset and labels

We used AnuraSet (Cañas et al., 2023), a Brazilian Neotropical anuran PAM dataset with strong temporal annotations (Zenodo DOI: 10.5281/zenodo.8342596; Scientific Data DOI: 10.1038/s41597-023-02666-2), comprising 1,612 one-minute recordings and 93,378 three-second segments from four sites in two Brazilian biomes, Atlantic Forest and Cerrado. Recordings were collected in 2019-2021, after AudioSet (2017), so AnuraSet recordings could not have entered AudioSet pretraining. Audio was segmented into three-second windows with a one-second step. A segment label for a species was positive when any strong-annotation event for that species overlapped the window. Because overlapping windows from the same one-minute recording are dependent, the recording, not the segment, was treated as the independent sampling unit throughout splitting and uncertainty estimation.

Thirty-two species met the preregistered eligibility rule, at least 10 positive recordings overall by strong labels and at least 3 positive recordings in test, and entered cmAP, micro-mAP, macro-F1 and per-species analyses. The remaining 10 species were excluded from these metrics. The probe output layer retained all 42 AnuraSet species.

### 2.2 Grouped split

Recordings were partitioned by site-date blocks to prevent the same block appearing in more than one partition. The registered split used seed 4775 and contained 1,122 training recordings (64,990 segments), 247 validation recordings (14,294 segments) and 243 test recordings (14,094 segments), across 325 site-date blocks with no block leakage. Minimum eligible-species support was five positive recordings in training, two in validation and three in test. Leave-site-out evaluation was not used as the primary design because 37 of 42 species occur at a single site and only five occur at two or more sites, which would make most species unevaluable under site holdout. Seed 4775 was selected before embedding extraction by a deterministic metadata-only search because an earlier seed left four eligible species without validation positives; no model result informed this choice.

### 2.3 Frozen backbones and front-ends

Audio was resampled to 16 kHz from the original 22.05 kHz. Both backbones were AudioSet-pretrained and frozen, using checkpoints Cnn14_16k_mAP=0.438.pth and audioset_10_10_0.4593.pth, with AST positional embeddings cropped/interpolated for three-second inputs as in the frozen extractor. Experiments ran on a Dell G15 notebook with an NVIDIA RTX 3050 Laptop GPU (4 GB) and 8 GB RAM under Windows, using Python 3.14 and PyTorch 2.11.0+cu128, with torchaudio 2.11.0+cu128 for parity checking. PANNs CNN14 produced 9 by 2048 tokens and AST produced 29 by 768 tokens for each three-second segment. Native front-ends were preserved and verified against reference implementations before extraction. AST log-mel features matched torchaudio kaldi.fbank with maximum absolute difference 0.001032 on three real training segments. Train and validation embeddings were extracted before OSF registration was finalized, without accessing test recordings or fitting any probe models prior to registration; test embeddings were extracted only after validation choices were frozen.

Full fine-tuning was not executed. A preregistered contingency clause specified frozen-backbone probing if a real hardware smoke test projected full fine-tuning above the registered compute bound; the projection was approximately 45.1 GPU-hours, so the frozen regime was adopted before test access. Consequently, conclusions concern pretrained representations under probing, not end-to-end adapted models.

### 2.4 Probes and training

Each arm received the same two probe regimes. The linear probe mean-pooled tokens over time and applied Linear(dim, 42) with bias. The attentive probe applied LayerNorm without affine parameters over tokens, Linear(dim, 1) without bias to obtain attention scores, softmax over time, a weighted sum of the original tokens, and Linear(dim, 42) with bias. Trainable parameter counts were 86,058 (CNN14 linear), 88,106 (CNN14 attentive), 32,298 (AST linear) and 33,066 (AST attentive).

Probe training on frozen embeddings used no data augmentation, SpecAugment or Mixup. It used BCEWithLogitsLoss without positive-class weighting, AdamW with weight decay 1e-4, constant learning rate, batch size 256 and at most 50 epochs. The learning-rate grid was 3e-4, 1e-3 and 3e-3, with seeds 42, 1332 and 2026. Early stopping monitored validation cmAP with patience eight and minimum improvement 1e-4, restoring the best validation epoch. For each arm and probe, learning rate was selected by mean validation cmAP across the three seeds, and those three seed models were reported without retraining. Selected learning rates were 0.003 for both CNN14 probes and 0.001 for both AST probes. One global macro-F1 threshold per model, probe and seed was selected only on validation over 0.05 to 0.95 in steps of 0.05.

An implementation deviation was detected and corrected before the test set was opened. The first attentive-probe training run omitted the registered LayerNorm and included a bias in the attention scorer. Because test embeddings had not been extracted and no test result had been seen, all 18 attentive runs were retrained with the registered architecture, including validation-only learning-rate and threshold selection; the selected AST attentive learning rate changed to 0.001. The linear probe was exact as registered and was not retrained. The test set was then evaluated once on the corrected models. This deviation and correction are reported here in the main Methods because the attentive regime defines the primary contrast.

### 2.5 Metrics and uncertainty

Metrics were class-mean average precision (cmAP), micro-averaged mean average precision (micro-mAP, pooling all segment-species decisions) and macro-F1 over the 32 eligible species. Average precision used uninterpolated step integration of the precision-recall curve. Point estimates are means across the three seeds; standard deviations across seeds describe optimization variability only and are not generalization intervals.

Uncertainty for AST minus CNN14 contrasts used a paired bootstrap over one-minute test recordings with 2,000 replicas and bootstrap seed 20270101. The same resampled recordings were used for both models, and the delta was averaged across the three seeds within each replica. Intervals are 95% percentile intervals. If a bootstrap replica contained no positive recording for a species, that species was excluded from that replica's cmAP mean, while undefined per-species F1 terms in a replica were set to zero in macro-F1; the largest affected share was ADEMAR at 5.4% of replicas, consistent with its three positive test recordings.

## 3. Results

AST outperformed CNN14 in both probe regimes and on all three metrics (Table 1). Mean test cmAP was 0.5960 for CNN14 linear, 0.5601 for CNN14 attentive, 0.7027 for AST linear and 0.6925 for AST attentive. The highest absolute performance came from AST with the linear probe.

In the primary attentive contrast, AST exceeded CNN14 by 0.1324 cmAP (95% CI 0.1056 to 0.1539), 0.0704 micro-mAP (0.0664 to 0.0748) and 0.1222 macro-F1 (0.0911 to 0.1391). Per-seed cmAP deltas, in seed order 42, 1332 and 2026, were 0.1374, 0.1281 and 0.1317. In the secondary linear contrast, the cmAP difference was 0.1067 (95% CI 0.0777 to 0.1265), with micro-mAP and macro-F1 differences of 0.0568 (0.0532 to 0.0605) and 0.1043 (0.0757 to 0.1250), respectively. No interval approached zero.

Per-species attentive AP differences were positive for all 32 eligible species (Figure 1; Supplementary Table). The median delta was 0.1031 (interquartile range 0.0303 to 0.1726); 16 of 32 species gained at least 0.10 AP and 22 of 32 gained at least 0.05. The largest gains were for *Physalaemus nattereri* (PHYNAT, 0.3761 to 0.9155, delta 0.5394), *Elachistocleis matogrosso* (ELAMAT, delta 0.4822), *Boana prasina* (BOAPRA, delta 0.3760) and *Physalaemus marmoratus* (PHYMAR, delta 0.3331). The smallest gain was *Adenomera marmorata* (ADEMAR, 0.0108 to 0.0113, delta 0.0005), a species both systems effectively failed to recognize. In the linear regime, AST AP was higher for 30 of 32 species; the exceptions were ADEMAR (delta -0.0018) and *Rhinella icterica* (RHIICT, delta -0.0080).

The attentive probe underperformed the linear probe in both arms. Within-arm attentive-minus-linear bootstrap intervals for cmAP were -0.0539 to -0.0237 for CNN14 and -0.0195 to -0.0039 for AST. At species level, linear AP exceeded attentive AP in 29 of 32 species for CNN14 (mean drop 0.0359) and in 20 of 32 species for AST (mean drop 0.0103). Attentive pooling therefore widened the AST advantage without helping either arm in absolute terms.

Seed variability was small relative to sampling uncertainty. Standard deviations across seeds for cmAP ranged from 0.0003 to 0.0057, whereas paired bootstrap interval widths for the cmAP contrasts were approximately 0.048. Treating seed dispersion as a generalization interval would understate uncertainty by nearly an order of magnitude.

## 4. Discussion

The central finding is a large, consistent representation advantage for AST over CNN14 on AnuraSet under matched AudioSet pretraining and frozen-backbone probing. The advantage appeared in both probe regimes, across all three metrics, in every seed, and for every eligible species in the primary regime. That consistency makes it unlikely to be an artifact of one threshold, one seed or a few common species. The larger cmAP than micro-mAP gain is also informative: gains were concentrated where CNN14 was weak. The Spearman correlation between CNN14 attentive AP and the per-species delta was -0.513, consistent with ceiling effects in frequent species already near 0.86 to 0.96 AP and large gains in lower-support species where CNN14 performed poorly. For biodiversity monitoring, where rare or difficult species often carry the conservation signal, class-mean improvement is not a statistical nicety; it is close to the operational objective.

This result should not be read as proof that Transformers are universally superior to CNNs for bioacoustics. The estimand is system-level and bounded: one dataset, one taxon, one region, AudioSet pretraining, frozen backbones and light probes. AST residual advantages in initialization, mel resolution and token temporal resolution may contribute to the gap, particularly for short sparse anuran calls. Full fine-tuning could narrow, widen or reverse the ranking, and foundation models pretrained on large bioacoustic corpora answer a different question. The correct claim is narrower and still useful: when pretraining source and evaluation discipline are held comparable, AST representations transferred much better to this Neotropical anuran task than CNN14 representations.

The attentive-probe result qualifies recent probing guidance rather than contradicting it. Miron et al. (2026) found attentive and multi-layer probing beneficial, especially for Transformer representations, across BEANS (Hagiwara et al., 2023) and BirdSet (Rauch et al., 2025b), complementing BirdMAE (Rauch et al., 2025a) and recent anuran transfer evidence (Sims et al., 2026). Here, a single-layer light attentive probe over final tokens did not help either arm. Several mechanisms may explain the difference. AST tokens are already contextualized by self-attention, leaving less for a scalar temporal attention head to add. CNN14 tokens are fewer and higher-dimensional, so the attentive head had more parameters and less temporal resolution, a combination vulnerable to overfitting lower-support species. Multi-layer probing, adapters or stronger regularization might behave differently. The preregistered inclusion of both probes prevented a post hoc choice of whichever head flattered either system.

Methodologically, the study illustrates why evaluation unit matters. Overlapping segments are not independent, and seed replicates are not new field data. Grouped site-date splitting and paired recording bootstrap produced intervals far wider than seed dispersion, yet the AST advantage remained clearly positive. That combination, honest uncertainty with a surviving effect, is stronger evidence than a larger point estimate with understated error.

Operational adoption requires more than AP, consistent with workflow guidance for terrestrial bioacoustics (Kitzes et al., 2026). Inference cost, latency, energy use, calibration, threshold stability across sites and seasons, and performance under recorder and soundscape shift were not estimated here. CNN systems retain practical advantages in tooling maturity and deployment cost. The justified recommendation is therefore to prioritize AST-class representations in future Neotropical anuran benchmarks and pilot deployments, while validating cost and calibration locally before replacing an existing CNN pipeline.

Limitations are explicit. AnuraSet is a single Brazilian dataset; other taxa, regions and call structures may rank systems differently. Frozen probing measures representation transfer, not the ceiling after domain fine-tuning. Eligible-species macro metrics exclude the rarest classes by preregistered rule, and ADEMAR shows that some eligible species remain effectively unrecognized by both systems. Segment labels derived from overlap with strong annotations include boundary noise, although pairing makes that noise common to both arms. Finally, the attentive implementation deviation, although corrected before test access, is a reminder that preregistration only protects inference when code is audited against the registered architecture before outcomes are seen.

## 5. Conclusions

In a preregistered, grouped-split, paired-bootstrap comparison on AnuraSet, AST representations substantially outperformed PANNs CNN14 representations for Neotropical anuran PAM under comparable AudioSet pretraining and frozen-backbone probing. The primary cmAP advantage was 0.1324 with a 95% interval from 0.1056 to 0.1539, positive for all 32 eligible species. Light attentive pooling did not improve either system over linear probing. Future work should replicate across taxa and regions, test full fine-tuning and multi-layer probing, and measure deployment cost and calibration before operational recommendations are made.

## Data and code availability

AnuraSet is available from Zenodo (DOI: 10.5281/zenodo.8342596) under the license terms declared by its creators; attribution to Cañas et al. (2023) follows the stricter CC BY declaration, because the Zenodo record declares CC BY whereas the Scientific Data paper declares data CC0. The preregistration, split, extractor and parity records are available at OSF DOI: 10.17605/OSF.IO/XHVU4. Analysis scripts, frozen summaries, test results and hashes are available at https://github.com/lewanelfort/cnn14-vs-ast-anuraset. The related systematic-review preprint is available at DOI: 10.32942/X2VX12; empirical results reported here are not contained in that preprint.

## Funding

No external funding was received for this work.

## Competing interests

The author declares no competing interests.

## AI-use declaration

Muse (Meta) supported code preparation, numerical checking and manuscript drafting under the author's direction. External AI-assisted audit used Google Gemini. AI tools are not authors. The author verified the reported numbers against frozen result files and is solely responsible for the study design, analysis decisions and text.

## References

Cañas, J. S. et al. AnuraSet: a dataset for anuran call recognition in passive acoustic monitoring. Scientific Data (2023). DOI: 10.1038/s41597-023-02666-2.

Dosovitskiy, A. et al. An image is worth 16x16 words: Transformers for image recognition at scale. International Conference on Learning Representations (2021). arXiv:2010.11929.

Elfort, L. R. M. CNNs versus Audio Transformers for Neotropical passive acoustic monitoring: systematic review. EcoEvoRxiv (2026). DOI: 10.32942/X2VX12.

Gemmeke, J. F. et al. Audio Set: an ontology and human-labeled dataset for audio events. IEEE International Conference on Acoustics, Speech and Signal Processing, 776-780 (2017). DOI: 10.1109/ICASSP.2017.7952261.

Gong, Y., Chung, Y.-A. and Glass, J. AST: Audio Spectrogram Transformer. Interspeech (2021). arXiv:2104.01778.

Hagiwara, M. et al. BEANS: the benchmark of animal sounds. IEEE International Conference on Acoustics, Speech and Signal Processing (2023).

Kitzes, J. et al. Integrating AI models into ecological research workflows: the case of terrestrial bioacoustics. Methods in Ecology and Evolution 17, 257-271 (2026).

Kong, Q. et al. PANNs: large-scale pretrained audio neural networks for audio pattern recognition. IEEE/ACM Transactions on Audio, Speech, and Language Processing 28, 2880-2894 (2020). DOI: 10.1109/TASLP.2020.3030497.

Miron, M. et al. Multi-layer attentive probing improves transfer of audio representations for bioacoustics. IEEE International Conference on Acoustics, Speech, and Signal Processing (2026). DOI: 10.1109/ICASSP55912.2026.11464333.

Rauch, L. et al. Can masked autoencoders also listen to birds? Transactions on Machine Learning Research (2025a). arXiv:2504.12880.

Rauch, L. et al. BirdSet: a large-scale dataset for audio classification in avian bioacoustics. International Conference on Learning Representations (2025b). arXiv:2403.10380.

Sims, Y. et al. Cross-continental zero-shot anuran call classification with CLAP and denoising-based synthetic embedding generation. Methods in Ecology and Evolution 17, 2701-2712 (2026). DOI: 10.1111/2041-210x.70384.

van Merriënboer, B. et al. Perch 2.0: the bittern lesson for bioacoustics. arXiv:2508.04665 (2025).


## Table 1

See tabela-resultados-teste.md. Per-seed deltas follow seed order 42, 1332, 2026. Deltas were calculated before rounding.

## Figure 1

See figura-delta-ap-especies.pdf. Panel (a) shows per-species AP from CNN14 attentive (open square) to AST attentive (filled circle). Panel (b) shows the per-species delta with mean +0.1324. ADEMAR changed from 0.0108 to 0.0113, delta +0.0005, and its bar is nearly invisible at this scale.

## Supplementary Table

See tabela-ap-especies.md, including scientific names in italics in the formatted version, test positive recordings, bootstrap replicas without positives, and attentive and linear AP by species.
