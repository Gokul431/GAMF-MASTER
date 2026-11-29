# Table 4.6 Profile model comparison [SYNTHETIC PIPELINE TEST - NOT A FINDING]

GMM and LPA solutions for K = 2-6 with BIC, entropy, bootstrap stability and smallest class.

| data_label | model | k | bic | aic | icl | entropy_r2 | stability_ari_mean | stability_ari_sd | min_class_prop | silhouette | admissible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SYNTHETIC | GMM (full) | 2 | 1654.496 | 1440.741 | 1688.163 | 0.838 | 0.518 | 0.163 | 0.487 | 0.419 | False |
| SYNTHETIC | GMM (tied) | 2 | 1566.404 | 1436.947 | 1614.602 | 0.768 | 0.650 | 0.158 | 0.500 | 0.475 | False |
| SYNTHETIC | LPA (diagonal) | 2 | 2194.570 | 2107.261 | 2202.727 | 0.961 | 0.851 | 0.129 | 0.440 | 0.508 | True |
| SYNTHETIC | LPA (spherical) | 2 | 2139.272 | 2088.091 | 2147.457 | 0.961 | 0.859 | 0.140 | 0.433 | 0.508 | True |
| SYNTHETIC | GMM (full) | 3 | 1769.874 | 1447.737 | 1793.657 | 0.928 | 0.625 | 0.180 | 0.280 | 0.393 | False |
| SYNTHETIC | GMM (tied) | 3 | 1587.924 | 1434.381 | 1635.169 | 0.857 | 0.702 | 0.136 | 0.300 | 0.409 | False |
| SYNTHETIC | LPA (diagonal) | 3 | 1838.305 | 1705.837 | 1847.909 | 0.971 | 0.889 | 0.135 | 0.287 | 0.429 | True |
| SYNTHETIC | LPA (spherical) | 3 | 1770.391 | 1692.114 | 1780.646 | 0.969 | 0.882 | 0.146 | 0.287 | 0.430 | True |
| SYNTHETIC | GMM (full) | 4 | 1881.315 | 1450.795 | 1909.113 | 0.933 | 0.483 | 0.103 | 0.160 | 0.254 | False |
| SYNTHETIC | GMM (tied) | 4 | 1595.097 | 1417.470 | 1639.809 | 0.892 | 0.530 | 0.148 | 0.173 | 0.253 | False |
| SYNTHETIC | LPA (diagonal) | 4 | 1730.723 | 1553.096 | 1745.456 | 0.965 | 0.857 | 0.138 | 0.207 | 0.357 | True |
| SYNTHETIC | LPA (spherical) | 4 | 1634.881 | 1529.509 | 1649.345 | 0.965 | 0.901 | 0.121 | 0.207 | 0.359 | True |
| SYNTHETIC | GMM (full) | 5 | 1985.710 | 1446.807 | 2002.125 | 0.966 | 0.539 | 0.104 | 0.147 | 0.254 | False |
| SYNTHETIC | GMM (tied) | 5 | 1621.524 | 1419.812 | 1675.468 | 0.888 | 0.519 | 0.121 | 0.167 | 0.192 | False |
| SYNTHETIC | LPA (diagonal) | 5 | 1708.708 | 1485.921 | 1730.201 | 0.955 | 0.778 | 0.113 | 0.120 | 0.287 | True |
| SYNTHETIC | LPA (spherical) | 5 | 1599.701 | 1467.233 | 1625.409 | 0.947 | 0.820 | 0.108 | 0.127 | 0.294 | True |
| SYNTHETIC | GMM (full) | 6 | 2103.532 | 1456.245 | 2116.812 | 0.975 | 0.449 | 0.074 | 0.133 | 0.173 | False |
| SYNTHETIC | GMM (tied) | 6 | 1645.123 | 1419.326 | 1716.814 | 0.867 | 0.457 | 0.105 | 0.093 | 0.148 | False |
| SYNTHETIC | LPA (diagonal) | 6 | 1727.499 | 1459.552 | 1753.344 | 0.952 | 0.713 | 0.106 | 0.107 | 0.253 | False |
| SYNTHETIC | LPA (spherical) | 6 | 1602.469 | 1442.906 | 1639.113 | 0.932 | 0.751 | 0.105 | 0.120 | 0.257 | True |
