# References for the method comparison

Checked on 2026-11-27 against the works listed in section 五 (出处) of `0002-candidates-research.md`. Every field comes from a page that was fetched: the DOI resolver (doi.org, including content negotiation for its metadata), the publisher's page or API, the proceedings page, the arXiv abstract page, or the NCBI PMC ID converter. Each DOI listed below resolves to the work it is listed for. BibTeX: `references.bib` (same keys).

Status: **OK** means the claim in the notes matched. **Diff** means the claim was mostly right but one detail was off or needs care.

## Papers

| Key | Reference | DOI / URL | Verified from | Status and notes |
|---|---|---|---|---|
| idtrackerai2019 | Romero-Ferrero F, Bergomi MG, Hinz RC, et al. idtracker.ai: tracking all individuals in small or large collectives of unmarked animals. *Nature Methods* 16(2):179–182, 2019. | https://doi.org/10.1038/s41592-018-0295-5 | https://www.nature.com/articles/s41592-018-0295-5 ; doi.org metadata | OK. Online 2019-01-14, Feb 2019 issue. Not in PMC. |
| idtrackerai2026 | Torrents J, Costa T, de Polavieja G. New idtracker.ai rethinks multi-animal tracking as a representation learning problem to increase accuracy and reduce tracking time. *eLife* 14:RP107602, 2026. | https://doi.org/10.7554/eLife.107602 | https://api.elifesciences.org/articles/107602 ; doi.org metadata ; PMC ID converter (PMC13082788 = this DOI, PMID 41983457) | OK, with a caveat. Version of record 2026-04-15, but it sits in eLife **volume 14** (the 2025 volume) because the first Reviewed Preprint was posted 2025-08-13. The Reviewed Preprint title differs slightly ("New idtracker.ai: rethinking … tracking times"); cite the version-of-record title above. |
| trex2021 | Walter T, Couzin ID. TRex, a fast multi-animal tracking system with markerless identification, and 2D estimation of posture and visual fields. *eLife* 10:e64000, 2021. | https://doi.org/10.7554/eLife.64000 | https://api.elifesciences.org/articles/64000 ; doi.org metadata ; PMC ID converter (PMC8096434) | OK. Published 2021-02-26. |
| sleap2022 | Pereira TD, Tabris N, Matsliah A, et al. SLEAP: A deep learning system for multi-animal pose tracking. *Nature Methods* 19(4):486–495, 2022. | https://doi.org/10.1038/s41592-022-01426-1 | https://www.nature.com/articles/s41592-022-01426-1 ; doi.org metadata | OK. 21 authors. Online 2022-04-04. PMC9007740. |
| madlc2022 | Lauer J, Zhou M, Ye S, et al. Multi-animal pose estimation, identification and tracking with DeepLabCut. *Nature Methods* 19(4):496–504, 2022. | https://doi.org/10.1038/s41592-022-01443-0 | https://www.nature.com/articles/s41592-022-01443-0 ; doi.org metadata ; PMC ID converter (PMC9007739) | OK. Online 2022-04-12. |
| superanimal2024 | Ye S, Filippova A, Lauer J, et al. SuperAnimal pretrained pose estimation models for behavioral analysis. *Nature Communications* 15:5165, 2024. | https://doi.org/10.1038/s41467-024-48792-2 | https://www.nature.com/articles/s41467-024-48792-2 ; doi.org metadata | OK. Article number 5165, published 2024-06-21. |
| lmt2019 | de Chaumont F, Ey E, Torquet N, et al. Real-time analysis of the behaviour of groups of mice via a depth-sensing camera and machine learning. *Nature Biomedical Engineering* 3(11):930–942, 2019. | https://doi.org/10.1038/s41551-019-0396-1 | https://www.nature.com/articles/s41551-019-0396-1 ; doi.org metadata | Diff (wording only). "Live Mouse Tracker" is not in the title; cite the real title. Online 2019-05-20, November 2019 issue. Venue and year correct. Not in PMC. |
| vmtracking2025 | Azechi H, Takahashi S. vmTracking enables highly accurate multi-animal pose tracking in crowded environments. *PLOS Biology* 23(2):e3003002, 2025. | https://doi.org/10.1371/journal.pbio.3003002 | https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3003002 ; doi.org metadata ; PMC ID converter (PMC11845028) | OK. Published 2025-02-10. |
| adpt2025 | Tang G, Han Y, Sun X, et al. Anti-drift pose tracker (ADPT), a transformer-based network for robust animal pose estimation cross-species. *eLife* 13:RP95709, 2025. | https://doi.org/10.7554/eLife.95709 | https://api.elifesciences.org/articles/95709 ; doi.org metadata ; PMC ID converter (PMC12055000) | OK, with a caveat. Version of record 2025-05-06, in eLife **volume 13** (first Reviewed Preprint 2024-05-14). |
| sam2_2025 | Ravi N, Gabeur V, Hu Y-T, et al. SAM 2: Segment Anything in Images and Videos. *International Conference on Learning Representations (ICLR)* 2025, pp. 28085–28128. | https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html ; arXiv:2408.00714 | the proceedings page ; https://arxiv.org/abs/2408.00714 ; https://iclr.cc/virtual/2025/oral/31878 | OK. ICLR 2025 oral. No DOI. 18 authors. |
| sam3_2026 | Carion N, Gustafson L, Hu Y-T, et al. SAM 3: Segment Anything with Concepts. *ICLR* 2026, pp. 138846–138923. | https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html ; arXiv:2511.16719 | the proceedings page ; https://arxiv.org/abs/2511.16719 | OK. No DOI. 38 authors. arXiv v1 2025-11-20, v2 2026-03-28. |
| samurai2024 | Yang C-Y, Huang H-W, Chai W, et al. SAMURAI: Adapting Segment Anything Model for Zero-Shot Visual Tracking with Motion-Aware Memory. arXiv:2411.11922, 2024. | https://arxiv.org/abs/2411.11922 | https://arxiv.org/abs/2411.11922 | OK, **preprint only**. The arXiv page gives no venue or DOI (v2 2024-11-30); Crossref and a web search found no published version. |
| dam4sam2025 | Videnovic J, Lukezic A, Kristan M. A Distractor-Aware Memory for Visual Object Tracking with SAM2. *Proc. IEEE/CVF CVPR* 2025, pp. 24255–24264. | https://doi.org/10.1109/CVPR52734.2025.02259 ; arXiv:2411.17576 | https://openaccess.thecvf.com/content/CVPR2025/html/Videnovic_A_Distractor-Aware_Memory_for_Visual_Object_Tracking_with_SAM2_CVPR_2025_paper.html ; doi.org (→ IEEE Xplore 11094917) | OK. The notes gave only the poster page. A journal extension exists: Videnović J, Kristan M, Lukežič A, "Distractor-Aware Memory-Based Visual Object Tracking", *IJCV* 134(5), 2026, https://doi.org/10.1007/s11263-026-02790-7 (resolver metadata only). |
| sam2mot2026 | Jiang J, Wang Z, Zhao M, et al. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation. *Proc. AAAI Conference on Artificial Intelligence* 40(7):5388–5396, 2026. | https://doi.org/10.1609/aaai.v40i7.37455 | doi.org metadata (resolves to https://ojs.aaai.org/index.php/AAAI/article/view/37455) | OK. Published 2026-03-14. The AAAI page itself refused scripted access (bot check), so the fields come from the DOI resolver only. |
| bytetrack2022 | Zhang Y, Sun P, Jiang Y, et al. ByteTrack: Multi-object Tracking by Associating Every Detection Box. In *Computer Vision – ECCV 2022*, Lecture Notes in Computer Science, Springer, pp. 1–21, 2022. | https://doi.org/10.1007/978-3-031-20047-2_1 ; arXiv:2110.06864 | https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php (links the DOI) ; doi.org metadata | OK. The LNCS **volume number could not be confirmed** (Springer blocks scripted access and the metadata leaves it out), so it is omitted. |
| ocsort2023 | Cao J, Pang J, Weng X, et al. Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking. *Proc. IEEE/CVF CVPR* 2023, pp. 9686–9696. | https://doi.org/10.1109/CVPR52729.2023.00934 ; arXiv:2203.14360 | https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html ; doi.org (→ IEEE Xplore 10204818) | OK. |
| botsort2022 | Aharon N, Orfaig R, Bobrovsky B-Z. BoT-SORT: Robust Associations Multi-Pedestrian Tracking. arXiv:2206.14651, 2022. | https://arxiv.org/abs/2206.14651 | https://arxiv.org/abs/2206.14651 | **Preprint only.** The arXiv page has no journal reference or DOI (v2 2022-07-07); Crossref and a web search found no conference or journal version. Cite it as an arXiv preprint. |
| boxmot | Broström M, Kozak M. BoxMOT: pluggable state-of-the-art multi-object tracking modules. Software, version 26.0.0, 2026. | https://github.com/mikel-brostrom/boxmot (release v26.0.0) | https://github.com/mikel-brostrom/boxmot/releases/tag/v26.0.0 ; CITATION.cff in the repository ; https://pypi.org/project/boxmot/ ; https://zenodo.org/records/8132989 | **No DOI for 26.0.0.** The README's Zenodo badge (10.5281/zenodo.8132989) is version 10.0.15 from 2023-06-27; its concept DOI 10.5281/zenodo.7452873 holds only versions 8, 9 and 10.0.15. Cited as the repository at v26.0.0 (released 2026-10-27, also the latest on PyPI). |

Not checked: the bidirectional-VOS bioRxiv preprint (10.1101/2025.09.22.677949) in the same list, because it was outside this task.

## Software licenses

Read from each repository's license file through the GitHub or GitLab API, and from PyPI where noted.

| Software | Repository | License |
|---|---|---|
| idtracker.ai | https://gitlab.com/polavieja_lab/idtrackerai | GPL-3.0 (LICENSE file is GPL v3; the PyPI classifier for 6.0.14 says GPLv3 or later) |
| TRex | https://github.com/mooch443/trex | AGPL-3.0 or later; the `Application/src/commons` directory is separately GPL-3.0 (GitHub shows "Other") |
| SLEAP | https://github.com/talmolab/sleap | BSD-3-Clause-Clear |
| sleap-nn | https://github.com/talmolab/sleap-nn | GPL-3.0 |
| sleap-io | https://github.com/talmolab/sleap-io | BSD-3-Clause |
| DeepLabCut | https://github.com/DeepLabCut/DeepLabCut | LGPL-3.0 |
| SAM 2 | https://github.com/facebookresearch/sam2 | Apache-2.0 |
| SAM 3 | https://github.com/facebookresearch/sam3 | Custom "SAM License" from Meta (last updated 2025-11-19), not an OSI license |
| boxmot | https://github.com/mikel-brostrom/boxmot | AGPL-3.0 (third-party components keep their own notices) |
| roboflow trackers | https://github.com/roboflow/trackers | Apache-2.0 |
| lmt-analysis | https://github.com/fdechaumont/lmt-analysis | GPL-3.0 |
| ADPT | https://github.com/tangguoling/ADPT | No license file at the repo root. The README says the current "Research Edition 2.0" is under a non-commercial "ADPT Toolbox Research Edition License" (`release/RESEARCH_LICENSE.txt`) and that earlier versions were GPL-3.0 |
| SAMURAI | https://github.com/yangchris11/samurai | Apache-2.0 |
| DAM4SAM | https://github.com/jovanavidenovic/DAM4SAM | Apache-2.0 |
| SAM2MOT | https://github.com/TripleJoy/SAM2MOT | Apache-2.0 |
| OC-SORT | https://github.com/noahcao/OC_SORT | MIT |
| BoT-SORT | https://github.com/NirAharon/BoT-SORT | MIT |
| ByteTrack | https://github.com/ifzhang/ByteTrack (now redirects to https://github.com/FoundationVision/ByteTrack) | MIT |
