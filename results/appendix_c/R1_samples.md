# R1 - Initial population samples

Samples were collected using LHS, for the initial iteration of data collection, followed by a search space analysis as detailed in Sections 4.4, 6.1, and Appendix C.
- Seed: 46
- Feasible samples: 45
- Measured samples: 31
- Expended budget: around 80.58$
- Provider: AWS.

Nr. inference steps|Res|Scheduler|Generated images|Generator instance|Evaluator instance|Pricing|Compute units|Storge|Feasible|Accuracy|Runtime|Cost|FID|Accuracy (validation set)|Runtime (m)|Storage cost|Root volume cost|Gen. runtime|Eval. runtime|Dataset size (GB)
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
100|640|Euler|500|g4dn.4xlarge|g4dn.12xlarge|On-Demand|2|EFS bursting|TRUE|0.324|10857.08|9.98|66.30|0.429|180.95|0.033|0.022|9,152.54|1717.37|0.29
25|640|DDIM|200|g4dn.xlarge|g5.xlarge|On-Demand|4|EFS bursting|TRUE|0.274|1557.16|0.90|84.50|0.389|25.95|0.014|0.004|850.13|659.72|0.12
50|256|UNIPC|200|g5.xlarge|g4dn.12xlarge|On-Demand|2|EBS io2|FALSE|||||||||||
4|256|DDIM|100|g4dn.xlarge|g4dn.12xlarge|Spot|4|S3 Standard|TRUE|0.169|869.63|0.37|280.57|0.168|14.49|0.128|0.002|380.37|545.90|0.01
4|512|UNIPC|200|g4dn.12xlarge|g4dn.xlarge|On-Demand|4|S3 Standard|TRUE|0.232|2042.94|1.18|88.01|0.370|34.05|0.255|0.002|540.59|1468.70|0.07
25|512|UNIPC|1000|g4dn.xlarge|g5.xlarge|On-Demand|4|S3 Standard|TRUE|0.408|12273.67|6.37|72.45|0.421|204.56|1.277|0.019|1,787.43|10542.06|0.39
25|640|UNIPC|500|g4dn.4xlarge|g4dn.4xlarge|Spot|4|EFS bursting|TRUE||||||0.00|||||
10|256|DDIM|500|g4dn.xlarge|g4dn.4xlarge|Spot|1|EBS io2|TRUE|||||||||||
10|256|Euler|500|g5.xlarge|g4dn.4xlarge|On-Demand|2|EBS io2|FALSE|||||||||||
50|256|DPM|200|g4dn.4xlarge|g4dn.4xlarge|Spot|2|S3 Standard|TRUE|0.186|1969.54|0.59|215.62|0.187|32.83|0.255|0.003|679.95|1255.98|0.02
10|256|DPM|1000|g4dn.12xlarge|g4dn.12xlarge|Spot|2|EBS gp3|FALSE|||||||||||
10|640|Euler|1000|g4dn.12xlarge|g4dn.xlarge|Spot|1|S3 Standard|TRUE|0.398|16150.61|4.11|70.34|0.453|269.18|1.277|0.017|4,177.01|11909.02|0.55
25|512|Euler|1000|g5.xlarge|g4dn.4xlarge|On-Demand|1|EBS io2|TRUE|0.400|4667.41|2.54|71.07|0.421|77.79|1.350|0.005|2,620.65|2135.03|5.00
25|256|DDIM|100|g4dn.12xlarge|g4dn.4xlarge|On-Demand|2|S3 Standard|TRUE|0.205|973.55|0.86|240.61|0.209|16.23|0.128|0.001|484.67|545.71|0.01
25|256|Euler|1000|g4dn.xlarge|g4dn.xlarge|On-Demand|1|EBS gp3|TRUE|0.298|3318.01|0.62|178.60|0.276|55.30|0.000|0.004|2,272.47|1133.66|2.00
4|640|Euler|100|g5.xlarge|g4dn.xlarge|On-Demand|4|EBS io2|FALSE|||||||||||
100|512|DPM|100|g4dn.4xlarge|g4dn.12xlarge|On-Demand|1|EBS io2|TRUE|0.266|2676.26|2.04|114.66|0.242|44.60|0.784|0.003|2,366.64|397.73|5.00
4|512|Euler|1000|g4dn.4xlarge|g4dn.4xlarge|Spot|2|EBS io2|FALSE|||||||||||
10|256|UNIPC|200|g4dn.12xlarge|g4dn.12xlarge|Spot|2|EBS io2|FALSE|||||||||||
10|640|UNIPC|1000|g4dn.12xlarge|g4dn.12xlarge|Spot|4|S3 Standard|TRUE|||||||||||
4|640|UNIPC|100|g4dn.4xlarge|g5.xlarge|On-Demand|1|EFS bursting|TRUE|0.217|971.27|0.36|109.60|0.264|16.19|0.005|0.001|518.84|465.20|0.06
4|640|DPM|500|g4dn.12xlarge|g4dn.xlarge|On-Demand|4|EBS gp3|FALSE|||||||||||
25|640|DPM|200|g4dn.xlarge|g4dn.xlarge|On-Demand|4|S3 Standard|TRUE|0.266|2430.48|1.08|83.51|0.394|40.51|0.255|0.005|816.91|1670.15|0.12
4|512|Euler|500|g4dn.xlarge|g4dn.xlarge|On-Demand|2|EFS bursting|TRUE|0.289|2284.39|0.53|70.98|0.421|38.07|0.018|0.003|666.18|1357.40|0.16
50|256|DPM|100|g4dn.4xlarge|g5.xlarge|On-Demand|2|S3 Standard|TRUE|0.211|1057.83|0.66|260.76|0.220|17.63|0.128|0.002|492.59|531.49|0.01
10|640|UNIPC|500|g4dn.4xlarge|g5.xlarge|Spot|1|EFS bursting|TRUE|||||||||||
4|512|UNIPC|200|g4dn.12xlarge|g5.xlarge|Spot|4|EBS gp3|FALSE|||||||||||
10|640|Euler|200|g4dn.4xlarge|g4dn.xlarge|On-Demand|1|EFS bursting|TRUE|0.267|1849.68|0.74|83.23|0.422|30.83|0.012|0.002|1,093.83|768.76|0.11
50|640|DDIM|200|g4dn.4xlarge|g4dn.12xlarge|On-Demand|1|EBS gp3|TRUE|0.282|4504.49|2.60|84.40|0.397|75.07|0.000|0.005|3,890.22|702.40|2.00
50|640|Euler|1000|g5.xlarge|g5.xlarge|On-Demand|2|EFS bursting|TRUE|0.400|6368.41|3.49|68.97|0.445|106.14|0.065|0.011|3,559.71|2821.67|0.59
10|512|DPM|1000|g4dn.xlarge|g4dn.xlarge|On-Demand|4|EBS gp3|FALSE|||||||||||
50|512|DDIM|1000|g4dn.xlarge|g4dn.4xlarge|On-Demand|2|EBS gp3|FALSE|||||||||||
100|256|DDIM|100|g5.xlarge|g4dn.12xlarge|Spot|2|EFS bursting|TRUE|0.183|954.06|0.34|258.07|0.176|15.90|0.001|0.002|566.18|340.51|0.01
4|512|Euler|100|g4dn.xlarge|g4dn.4xlarge|Spot|1|EBS gp3|TRUE|0.242|873.21|0.10|115.80|0.267|14.55|0.000|0.001|550.16|411.00|2.00
50|640|UNIPC|500|g5.xlarge|g4dn.4xlarge|Spot|1|S3 Standard|TRUE|||||||||||
100|640|UNIPC|100|g5.xlarge|g4dn.xlarge|Spot|2|EFS bursting|TRUE|0.236|3879.10|1.32|109.50|0.255|64.65|0.007|0.003|2,730.87|493.84|0.06
50|256|UNIPC|200|g5.xlarge|g4dn.12xlarge|On-Demand|2|EFS bursting|TRUE|0.162|1080.54|1.10|216.16|0.212|18.01|0.002|0.002|586.12|516.06|0.02
10|512|DDIM|100|g4dn.4xlarge|g5.xlarge|Spot|1|S3 Standard|TRUE|||||||||||
50|512|Euler|1000|g4dn.xlarge|g4dn.4xlarge|Spot|4|EBS io2|FALSE|||||||||||
25|640|DDIM|1000|g5.xlarge|g4dn.12xlarge|Spot|1|EBS io2|TRUE|||||||||||
50|256|DPM|1000|g5.xlarge|g4dn.12xlarge|Spot|4|EBS io2|FALSE|||||||||||
100|256|DDIM|100|g4dn.12xlarge|g4dn.xlarge|On-Demand|1|S3 Standard|TRUE|0.159|1507.87|1.46|258.68|0.150|25.13|0.128|0.002|1,014.64|550.01|0.01
4|256|Euler|1000|g4dn.12xlarge|g5.xlarge|Spot|1|EBS gp3|TRUE|||||||||||
100|256|DPM|200|g4dn.12xlarge|g4dn.12xlarge|On-Demand|4|EBS io2|FALSE|||||||||||
25|512|DPM|500|g4dn.4xlarge|g4dn.4xlarge|Spot|2|S3 Standard|TRUE|||||||||||
100|512|DDIM|100|g4dn.12xlarge|g5.xlarge|Spot|1|EBS io2|TRUE|0.337|3260.02|3.74|113.09|0.314|54.33|0.430|0.003|2,374.21|371.22|5.00
25|640|DDIM|500|g4dn.xlarge|g5.xlarge|Spot|4|EBS gp3|FALSE|||||||||||
10|512|UNIPC|500|g5.xlarge|g4dn.4xlarge|On-Demand|4|EFS bursting|TRUE|0.312|1841.34|1.27|69.85|0.385|30.69|0.021|0.004|504.53|1349.83|0.19
25|256|Euler|200|g4dn.xlarge|g4dn.12xlarge|Spot|2|EBS gp3|FALSE|||||||||||
4|512|DPM|200|g4dn.xlarge|g5.xlarge|Spot|1|S3 Standard|TRUE|0.193|1997.65|0.42|90.75|0.363|33.29|0.150|0.002|586.66|1407.17|0.07
10|256|UNIPC|100|g5.xlarge|g4dn.xlarge|On-Demand|4|S3 Standard|TRUE|0.165|878.15|0.59|255.09|0.185|14.64|0.128|0.002|382.56|552.29|0.01
25|512|DDIM|500|g5.xlarge|g4dn.xlarge|On-Demand|2|EBS gp3|FALSE|||||||||||
50|640|UNIPC|500|g4dn.4xlarge|g4dn.12xlarge|On-Demand|1|EBS io2|TRUE|0.325|10582.51|7.61|66.31|0.405|176.38|3.011|0.012|8,985.30|1625.22|5.00
100|256|DDIM|200|g4dn.xlarge|g4dn.12xlarge|On-Demand|4|EBS gp3|FALSE|||||||||||
100|512|Euler|200|g4dn.12xlarge|g4dn.xlarge|Spot|4|EBS gp3|FALSE|||||||||||
4|640|UNIPC|200|g4dn.12xlarge|g4dn.4xlarge|Spot|1|EFS bursting|TRUE|||||||||||
25|640|DDIM|500|g4dn.xlarge|g4dn.4xlarge|Spot|1|S3 Standard|TRUE|||||||||||
100|512|Euler|1000|g4dn.12xlarge|g4dn.xlarge|On-Demand|4|S3 Standard|FALSE||14400.00|20.73|||240.00|||||
50|256|DDIM|500|g4dn.xlarge|g4dn.4xlarge|On-Demand|2|EFS bursting|TRUE|0.193|2007.33|0.77|192.70|0.263|33.46|0.005|0.004|1,259.35|760.93|0.05
25|640|DPM|500|g5.xlarge|g4dn.xlarge|Spot|1|EBS gp3|TRUE|0.322|7123.43|1.41|66.50|0.431|118.72|0.010|0.004|4,370.28|2751.18|2.00
25|512|Euler|1000|g5.xlarge|g5.xlarge|On-Demand|4|EBS io2|FALSE|||||||||||
100|640|DDIM|500|g4dn.4xlarge|g4dn.xlarge|Spot|4|EBS gp3|FALSE|||||||||||
100|512|DDIM|100|g5.xlarge|g5.xlarge|On-Demand|2|EFS bursting|TRUE|0.223|1207.26|0.70|113.15|0.262|20.12|0.004|0.002|755.34|404.58|0.04
4|512|DPM|1000|g5.xlarge|g4dn.12xlarge|Spot|1|EBS gp3|TRUE|||||||||||
100|256|UNIPC|500|g4dn.4xlarge|g5.xlarge|Spot|1|EBS io2|TRUE|||||||||||
50|512|UNIPC|100|g4dn.4xlarge|g4dn.4xlarge|Spot|4|EFS bursting|TRUE|||||||||||
100|640|DPM|100|g4dn.4xlarge|g4dn.4xlarge|Spot|2|EBS io2|FALSE|||||||||||
4|256|DPM|100|g4dn.12xlarge|g5.xlarge|Spot|2|EFS bursting|TRUE|||||||||||
10|256|DPM|200|g4dn.12xlarge|g5.xlarge|On-Demand|2|EBS gp3|FALSE|||||||||||