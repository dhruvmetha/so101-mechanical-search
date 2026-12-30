# Dependency notes for release review

The build fetches header sources at the revisions listed below. Their licenses apply to the corresponding upstream code. Review notice requirements before distributing binaries or vendoring source.

| Dependency | Pinned version and license |
|---|---|
| VAMP | [7a5052d, Apache 2.0](https://github.com/KavrakiLab/vamp/blob/7a5052da0565ac17825af217ea82978ad46b28f6/LICENSE.txt) |
| Nigh | [9713099, BSD terms](https://github.com/kavrakilab/nigh/tree/97130999440647c204e0265d05a997dbd8da4e70) |
| pdqsort | [b1ef26a, zlib terms](https://github.com/orlp/pdqsort/blob/b1ef26a55cdb60d236a5cb199c4234c704f46726/license.txt) |

Install Eigen, MuJoCo, NumPy and pytest separately. Model geometry and mesh rights remain with the providers. Use an SO-101 XML model and assets you have permission to use. No upstream license has been applied to the adapter itself.
