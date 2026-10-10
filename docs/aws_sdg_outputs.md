# Experimental Results: Joint Optimization of Synthetic Data Generation and AWS Configuration

All reported data can be verified in the JSON evaluation and runtime metric files located in the indicated folders. These files serve as evidence of the execution, as they are generated directly by the pipeline utility functions responsible for tracking the optimization objectives. Differences may be observed in the reported runtime values because delays caused by the temporary unavailability of on-demand instances (reported in the corresponding table columns, e.g., Instance Waiting Time) have been subtracted. This adjustment prevents infrastructure-related delays from biasing the results and the Random Forest model's ability to learn meaningful relationships between compute instances and the optimization objectives. These delays are discussed in Section 4.5.5 of the thesis.

## 1. Preliminary sampling
This refers to Appendix C of the thesis.

Samples were collected using LHS, for the initial iteration of data collection, followed by a search space analysis as detailed in Sections 4.3 and Appendix C.
- Seed: 46
- Feasible samples: 45
- Measured samples: 31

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

## 2. SAEA joint-optimization
This refers to results in Section 6.2 of the thesis.

### 2.1. Initial population
Samples are collected using LHS for the initial iteration of data collection, followed by the execution of SAEA. The outputs of the pipeline executions are available in `/results/R2/observations`.

- Seed: 550284
- Oversampling: 76 samples to obtain 45 feasible configurations, which are used to initially train the Random Forest surrogate model before starting the genetic algorithm optimization process.

Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|Feasible|Accuracy (mAP)|Runtime (s)|Cost ($)|Cost Explorer est. ($)|FID|Accuracy (validation set)|Runtime (m)|Storage cost|Root volume cost|Gen. runtime|Eval. runtime|Dataset size (GB)
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
10|512|DPM|50|32|3|g6e.8xlarge|8|0|g4dn.2xlarge|3|EBS io2|FALSE||||||||||||
10|640|UNIPC|75|8|2|g6.2xlarge|16|1|g5.4xlarge|4|EFS bursting|TRUE|0.395|1228.35|1.001|1.08|126.77|0.481|20.47|0.017|0.003|418.42|732.46|0.16
10|256|UNIPC|75|32|1|g5.8xlarge|8|2|g6.2xlarge|4|EBS gp3|FALSE||||||||||||
25|512|DPM|75|4|3|g6e.xlarge|16|1|g5.4xlarge|2|EBS gp3|FALSE||||||||||||
50|512|DDIM|100|8|3|g6e.2xlarge|32|3|g6e.8xlarge|1|S3 Standard|TRUE|0.366|3974.08|5.728|5.89|128.17|0.404|66.23|0.370|0.004|937.19|3093.35|0.14
100|640|DDIM|100|8|3|g6e.2xlarge|4|2|g6.xlarge|1|EFS bursting|TRUE|0.368|2655.43|1.678|1.65|127.68|0.406|44.26|0.023|0.003|1814.81|853.47|0.21
10|512|UNIPC|100|8|0|g4dn.2xlarge|8|0|g4dn.2xlarge|1|EFS bursting|TRUE|0.379|1889.42|0.513|0.50|129.81|0.394|31.49|0.015|0.002|1015.87|886.15|0.13
25|640|UNIPC|100|16|3|g6e.4xlarge|8|3|g6e.2xlarge|3|S3 Standard|TRUE|0.383|3656.01|4.098|4.27|128.79|0.422|60.93|0.410|0.010|456.51|3255.76|0.21
10|512|DDIM|50|4|3|g6e.xlarge|16|3|g6e.4xlarge|4|EFS bursting|TRUE|0.321|798.46|1.300|1.44|127.62|0.371|13.31|0.008|0.002|328.27|423.02|0.07
4|512|UNIPC|75|16|2|g6.4xlarge|16|3|g6e.4xlarge|2|EBS gp3|FALSE||||||||||||
25|640|Euler|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|3|S3 Standard|TRUE|0.402|4492.63|3.916|4.25|174.00|0.451|74.88|0.420|0.006|635.14|3583.17|0.21
100|640|DPM|50|16|3|g6e.4xlarge|8|2|g6.2xlarge|4|S3 Standard|TRUE|0.352|1314.12|2.391|2.46|126.12|0.393|21.90|0.064|0.003|490.11|820.19|0.11
100|256|UNIPC|50|4|1|g5.xlarge|32|3|g6e.8xlarge|4|S3 Standard|TRUE|0.253|1141.90|1.859|1.76|308.88|0.171|19.03|0.064|0.003|533.98|664.61|0.01
10|640|DDIM|75|16|2|g6.4xlarge|16|0|g4dn.4xlarge|3|EBS io2|FALSE||||||||||||
4|256|Euler|50|32|2|g6.8xlarge|8|3|g6e.2xlarge|2|S3 Standard|TRUE|0.257|1020.28|1.063|1.12|250.80|0.257|17.00|0.064|0.001|331.04|685.57|0.02
10|256|DPM|75|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|TRUE|0.232|949.53|0.226|0.23|309.30|0.326|15.83|0.000|0.001|588.66|448.89|2.00
100|512|DDIM|100|32|3|g6e.8xlarge|32|3|g6e.8xlarge|1|S3 Standard|TRUE|0.331|4698.77|7.614|7.83|128.07|0.360|78.31|0.440|0.005|1569.46|3186.03|0.14
50|256|DPM|50|4|2|g6.xlarge|4|3|g6e.xlarge|4|S3 Standard|TRUE|0.261|1064.07|1.002|0.93|309.21|0.190|17.73|0.064|0.003|447.96|672.81|0.01
50|512|DPM|75|4|0|g4dn.xlarge|4|2|g6.xlarge|1|EFS bursting|TRUE|0.389|3248.77|0.654|0.64|127.71|0.511|54.15|0.011|0.003|2645.36|555.97|0.10
100|256|Euler|75|32|0|g4dn.8xlarge|32|2|g6.8xlarge|2|EBS gp3|FALSE||||||||||||
4|640|DDIM|75|16|0|g4dn.4xlarge|4|0|g4dn.xlarge|3|EFS bursting|TRUE|0.229|1268.54|0.716|0.71|147.54|0.473|21.14|0.017|0.002|431.38|850.03|0.16
50|640|Euler|100|4|3|g6e.xlarge|4|1|g5.xlarge|4|S3 Standard|TRUE|0.393|4210.13|2.660|3.15|128.68|0.445|70.17|0.410|0.010|500.46|3525.27|0.21
25|256|Euler|100|8|2|g6.2xlarge|32|3|g6e.8xlarge|2|S3 Standard|TRUE|0.272|3121.49|4.703|4.89|279.77|0.201|52.02|0.390|0.004|478.57|2699.33|0.03
50|640|DDIM|75|16|3|g6e.4xlarge|4|2|g6.xlarge|2|EBS io2|FALSE||||||||||||
10|640|UNIPC|50|8|3|g6e.2xlarge|4|0|g4dn.xlarge|1|EBS io2|TRUE|0.343|993.88|0.794|0.65|124.64|0.387|16.56|0.180|0.001|482.50|599.49|5.00
50|256|DPM|75|4|1|g5.xlarge|16|1|g5.4xlarge|2|EBS io2|FALSE||||||||||||
100|512|DPM|100|32|3|g6e.8xlarge|8|1|g5.2xlarge|2|EBS gp3|FALSE||||||||||||
10|640|DDIM|100|32|1|g5.8xlarge|8|2|g6.2xlarge|2|EFS bursting|TRUE|0.377|1379.96|1.252|1.24|134.36|0.405|23.00|0.023|0.002|554.01|838.72|0.21
4|512|UNIPC|50|16|3|g6e.4xlarge|32|2|g6.8xlarge|3|EBS io2|FALSE||||||||||||
10|256|DPM|50|32|0|g4dn.8xlarge|4|1|g5.xlarge|1|EBS gp3|TRUE|0.211|801.86|0.500|0.50|301.37|0.185|13.36|0.000|0.001|513.99|375.81|2.00
10|256|DDIM|50|4|1|g5.xlarge|16|1|g5.4xlarge|3|EBS io2|FALSE||||||||||||
25|256|DPM|50|8|0|g4dn.2xlarge|4|3|g6e.xlarge|2|EFS bursting|TRUE|0.242|808.41|0.478|0.46|307.84|0.154|13.47|0.002|0.001|449.00|372.42|0.01
10|512|DDIM|50|4|1|g5.xlarge|16|0|g4dn.4xlarge|3|EBS gp3|FALSE||||||||||||
50|256|Euler|50|16|2|g6.4xlarge|8|0|g4dn.2xlarge|3|EFS bursting|TRUE|0.221|849.72|0.670|0.76|292.00|0.194|14.16|0.002|0.002|408.57|393.92|0.01
4|512|UNIPC|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|4|S3 Standard|TRUE|0.343|1581.80|1.433|1.43|134.39|0.393|26.36|0.030|0.002|329.24|826.01|0.06
10|640|Euler|100|8|2|g6.2xlarge|4|1|g5.xlarge|3|EBS io2|FALSE||||||||||||
25|256|Euler|100|32|1|g5.8xlarge|4|3|g6e.xlarge|1|EFS bursting|TRUE|0.242|1143.73|0.883|0.87|280.32|0.213|19.06|0.003|0.001|643.60|512.95|0.03
100|256|Euler|75|8|1|g5.2xlarge|16|3|g6e.4xlarge|3|EBS gp3|FALSE||||||||||||
4|512|DDIM|50|8|0|g4dn.2xlarge|16|3|g6e.4xlarge|1|EFS bursting|TRUE|0.290|964.96|0.574|0.58|141.34|0.347|16.08|0.008|0.001|461.02|426.46|0.07
100|640|DPM|75|32|0|g4dn.8xlarge|32|1|g5.8xlarge|1|EBS io2|TRUE|0.357|8852.77|9.307|8.21|125.16|0.495|147.55|1.340|0.010|8168.24|712.33|5.00
4|256|DDIM|100|4|0|g4dn.xlarge|4|2|g6.xlarge|1|EBS io2|TRUE|0.248|874.64|0.493|0.40|317.91|0.204|14.58|0.180|0.001|521.99|440.77|5.00
10|512|DDIM|100|16|1|g5.4xlarge|4|3|g6e.xlarge|3|EBS gp3|FALSE||||||||||||
4|256|Euler|100|4|0|g4dn.xlarge|8|2|g6.2xlarge|4|EBS gp3|FALSE||||||||||||
100|512|DPM|100|8|2|g6.2xlarge|32|1|g5.8xlarge|2|S3 Standard|TRUE|0.363|5083.08|4.139|4.39|129.68|0.374|84.72|0.380|0.008|1835.95|3243.37|0.14
25|640|Euler|100|16|2|g6.4xlarge|4|0|g4dn.xlarge|1|EFS bursting|TRUE|0.396|2760.96|1.009|0.99|128.89|0.431|46.02|0.000|0.003|1591.61|1373.82|0.21
50|256|UNIPC|50|16|2|g6.4xlarge|8|1|g5.2xlarge|4|EFS bursting|TRUE|0.218|728.52|0.835|0.84|312.51|0.184|12.14|0.002|0.002|365.72|378.12|0.01
50|256|DDIM|100|8|1|g5.2xlarge|4|2|g6.xlarge|2|EFS bursting|TRUE|0.281|1160.61|0.673|0.72|304.23|0.187|19.34|0.003|0.002|634.81|478.62|0.03
50|640|UNIPC|50|16|1|g5.4xlarge|4|0|g4dn.xlarge|4|EBS io2|FALSE||||||||||||
100|256|DDIM|100|32|3|g6e.8xlarge|8|3|g6e.2xlarge|1|EBS io2|TRUE|0.276|1924.05|3.384|3.12|304.88|0.205|32.07|0.330|0.002|1566.47|445.62|5.00
50|640|DPM|50|4|3|g6e.xlarge|32|3|g6e.8xlarge|2|EBS gp3|FALSE||||||||||||
25|640|UNIPC|50|32|1|g5.8xlarge|32|2|g6.8xlarge|2|S3 Standard|TRUE|0.320|1775.27|1.624|1.54|125.86|0.379|29.59|0.064|0.002|571.75|837.57|0.11
25|512|DPM|75|4|2|g6.xlarge|32|0|g4dn.8xlarge|3|EBS gp3|FALSE||||||||||||
4|640|DDIM|100|8|2|g6.2xlarge|4|1|g5.xlarge|3|EBS io2|FALSE||||||||||||
25|640|UNIPC|75|8|0|g4dn.2xlarge|4|2|g6.xlarge|1|EFS bursting|TRUE|0.297|2954.71|0.800|0.78|124.96|0.444|49.25|0.000|0.003|2262.41|674.99|0.16
50|256|DPM|75|16|1|g5.4xlarge|16|1|g5.4xlarge|3|EBS io2|FALSE||||||||||||
4|640|DPM|75|8|0|g4dn.2xlarge|4|1|g5.xlarge|4|EBS gp3|FALSE||||||||||||
4|256|Euler|100|32|2|g6.8xlarge|32|3|g6e.8xlarge|4|S3 Standard|FALSE||||||||||||
10|640|DPM|75|16|3|g6e.4xlarge|16|3|g6e.4xlarge|1|EBS gp3|TRUE|0.360|1048.65|1.187|1.18|128.53|0.493|17.48|0.000|0.001|536.46|599.95|2.00
25|512|Euler|75|32|1|g5.8xlarge|8|1|g5.2xlarge|3|EBS gp3|FALSE||||||||||||
4|256|UNIPC|100|16|3|g6e.4xlarge|16|0|g4dn.4xlarge|2|S3 Standard|TRUE|0.308|3300.75|2.020|2.48|304.11|0.221|55.01|0.430|0.004|351.06|2765.46|0.03
100|256|Euler|50|8|0|g4dn.2xlarge|8|2|g6.2xlarge|2|EBS gp3|FALSE||||||||||||
100|512|UNIPC|100|4|3|g6e.xlarge|16|0|g4dn.4xlarge|4|S3 Standard|TRUE|0.387|3966.69|3.158|3.49|128.31|0.405|66.11|0.410|0.010|630.71|3332.03|0.14
25|512|Euler|75|4|0|g4dn.xlarge|32|2|g6.8xlarge|1|S3 Standard|TRUE|0.356|3449.62|1.757|1.90|129.06|0.530|57.49|0.260|0.004|1538.18|1967.58|0.10
50|640|UNIPC|75|32|1|g5.8xlarge|8|0|g4dn.2xlarge|3|EBS io2|FALSE||||||||||||
50|512|UNIPC|75|32|0|g4dn.8xlarge|8|1|g5.2xlarge|2|EFS bursting|TRUE|0.366|2075.90|2.515|2.51|127.35|0.479|34.60|0.000|0.004|1486.39|602.25|0.10
4|256|DPM|100|32|0|g4dn.8xlarge|32|2|g6.8xlarge|4|EBS io2|FALSE||||||||||||
100|640|Euler|75|32|2|g6.8xlarge|8|0|g4dn.2xlarge|3|EBS gp3|FALSE||||||||||||
4|256|DDIM|50|8|3|g6e.2xlarge|16|2|g6.4xlarge|2|EFS bursting|TRUE|0.230|2346.59|0.650|0.83|307.22|0.207|39.11|0.002|0.001|306.72|367.46|0.02
25|512|DDIM|100|4|1|g5.xlarge|16|1|g5.4xlarge|3|EFS bursting|TRUE|0.367|1419.28|1.087|1.13|126.88|0.404|23.65|0.000|0.003|608.90|762.99|0.14
50|512|Euler|50|16|2|g6.4xlarge|32|2|g6.8xlarge|4|EFS bursting|TRUE|0.331|912.01|1.233|1.23|126.82|0.398|15.20|0.007|0.003|501.68|429.51|0.07
50|640|Euler|100|4|2|g6.xlarge|16|1|g5.4xlarge|4|EBS io2|FALSE||||||||||||
100|640|UNIPC|50|32|0|g4dn.8xlarge|32|0|g4dn.8xlarge|1|S3 Standard|TRUE|0.344|6442.61|4.981|4.93|124.19|0.414|107.38|0.064|0.007|5563.32|935.97|0.11
100|512|DDIM|50|16|2|g6.4xlarge|32|3|g6e.8xlarge|4|EBS io2|FALSE||||||||||||
4|512|UNIPC|50|4|1|g5.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|TRUE|0.343|957.12|0.401|0.40|134.39|0.393|15.95|0.000|0.001|538.82|506.36|2.00
10|512|Euler|50|8|2|g6.2xlarge|8|1|g5.2xlarge|4|S3 Standard|TRUE|0.345|1131.71|0.863|0.89|125.20|0.371|18.86|0.064|0.002|329.50|829.60|0.07
25|512|DPM|75|8|0|g4dn.2xlarge|16|2|g6.4xlarge|2|EBS io2|FALSE||||||||||||

#### GPU type mapping
|Index|GPU|
|---|---|
|0|T4|
|1|A10G|
|2|L4 Tensor Core|
|3|L40S Tensor Core|

### 2.2. Candidates
The candidate solutions identified through surrogate model exploration are evaluated on the cloud provider to inform model retraining. Pipeline execution outputs, containing the extracted objective values, are stored in `/results/R2/observations`.

Gen|Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|Accuracy (mAP)|Runtime (s)|Cost ($)|Instance waiting time
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
0|10|512|UNIPC|100|8|0|g4dn.2xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.379|1832.07|0.504|
1|25|512|Euler|100|8|1|g5.2xlarge|4|2|g6.xlarge|2|EFS bursting|0.408|1292.00|0.731|
1|10|512|UNIPC|100|8|0|g4dn.2xlarge|16|0|g4dn.4xlarge|1|EFS bursting|0.379|1866.22|0.645|
1|10|640|DPM|75|16|0|g4dn.4xlarge|16|3|g6e.4xlarge|1|EBS io2|0.383|1857.33|1.744|
2|10|512|UNIPC|100|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.379|1887.26|0.429|
2|10|512|UNIPC|100|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|2|EFS bursting|0.379|1561.80|0.503|
3|10|256|DPM|50|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.245|815.88|0.196|
4|50|512|Euler|50|8|2|g6.2xlarge|8|1|g5.2xlarge|1|EBS io2|0.331|1484.80|1.017|
4|10|512|DPM|50|8|0|g4dn.2xlarge|4|2|g6.xlarge|1|EBS io2|0.345|1047.76|0.628|
6|10|512|Euler|100|8|0|g4dn.2xlarge|8|0|g4dn.2xlarge|3|EFS bursting|0.370|1366.58|0.664|
6|10|640|Euler|75|4|1|g5.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.356|1507.56|0.488|
6|10|640|DPM|75|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.393|2002.85|0.448|
6|10|512|DDIM|100|4|1|g5.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.299|1433.34|0.590|
8|10|640|DPM|50|4|3|g6e.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.342|955.81|0.548|
10|10|512|DPM|50|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.338|1177.18|0.270|
12|10|512|DPM|75|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.361|1542.45|0.352|
13|10|512|DPM|50|4|0|g4dn.xlarge|4|0|g4dn.xlarge|1|EBS gp3|0.338|1167.89|0.231|
13|10|512|DPM|100|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.379[¹](#nota1)|1887.26[¹](#nota1)|0.429[¹](#nota1)|
16|10|512|Euler|100|8|1|g5.2xlarge|4|0|g4dn.xlarge|1|EBS gp3|0.349|1415.34|0.438|
17|10|512|DPM|75|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|4|EFS bursting|0.361|1230.19|0.557|
17|10|512|DPM|50|4|0|g4dn.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.338|1213.02|0.354|
17|10|640|DPM|75|8|0|g4dn.2xlarge|8|0|g4dn.2xlarge|3|EFS bursting|0.393|1429.32|0.702|
17|10|512|DPM|75|4|3|g6e.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.361|1057.37|0.594|
18|10|640|DPM|100|4|3|g6e.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.391|1606.76|0.671|
18|10|512|DPM|100|4|3|g6e.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.365|2124.14|0.698|840.00
18|10|512|DPM|75|4|0|g4dn.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.361|1469.86|0.438|
18|10|640|DPM|75|4|0|g4dn.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.393|2062.53|0.592|
19|10|640|DPM|75|4|3|g6e.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.356|2158.21|0.570|
19|10|640|DPM|75|4|2|g6.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.365|1603.76|0.460|
19|10|640|DPM|100|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.393|2609.28|0.582|
19|10|640|DPM|75|8|2|g6.2xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.365|1532.90|0.488|
19|10|640|DPM|75|4|3|g6e.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.356|1221.99|0.685|
19|10|640|DPM|75|8|0|g4dn.2xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.393|1986.43|0.544|
19|10|512|DPM|75|4|3|g6e.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.361|1316.23|0.498|180.00
20|10|512|DPM|75|8|2|g6.2xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.386|1239.02|0.504|
20|10|640|DPM|75|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|3|EFS bursting|0.321|1542.08|0.609|
20|10|512|DPM|75|8|2|g6.2xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.386|1215.34|0.393|
20|10|640|DPM|50|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.296|1523.85|0.391|269.00
23|10|512|DPM|75|8|3|g6e.2xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.348|1136.77|0.639|913.00
48|10|512|DPM|75|8|3|g6e.2xlarge|16|3|g6e.4xlarge|4|EFS bursting|0.344|897.26|1.735|1,213.00
49|10|512|DPM|75|4|3|g6e.xlarge|16|3|g6e.4xlarge|4|EFS bursting|0.344|939.72|1.471|
51|10|512|Euler|75|4|3|g6e.xlarge|16|3|g6e.4xlarge|4|EFS bursting|0.347|940.93|1.471|
53|10|512|DPM|75|8|2|g6.2xlarge|16|3|g6e.4xlarge|4|EFS bursting|0.338|909.57|1.094|
54|10|512|Euler|100|8|1|g5.2xlarge|4|3|g6e.xlarge|4|EFS bursting|0.401|1094.93|1.076|
54|10|512|DPM|75|8|2|g6.2xlarge|8|3|g6e.2xlarge|4|EFS bursting|0.338|949.67|0.997|
55|10|512|Euler|75|16|2|g6.4xlarge|16|3|g6e.4xlarge|4|EFS bursting|0.378|900.19|1.228|675.00
56|10|512|Euler|100|8|1|g5.2xlarge|4|2|g6.xlarge|4|EFS bursting|0.399|1115.62|0.860|

The reported candidate set consists of 47 configurations rather than 50 because erroneous duplicate executions were omitted from this summary; nevertheless, these duplicates were intentionally retained during the optimization process to preserve reproducibility, as discussed in Section 2.4.

<a name="nota1">¹</a> The record flagged in generation 13 of the joint optimization contains inaccurate objective values because, during execution, the output from a different but similar configuration was mistakenly used. The discrepancy is minimal (the original values were accuracy 0.3645, runtime 1822.38, and cost 0.417), and the configuration is not part of the Pareto set; therefore, any resulting bias in the surrogate model is expected to be limited and absorbed. However, correcting the measurement, despite the small discrepancy, would alter the optimization trajectory, leading to different candidate configurations and consequently requiring new cloud measurements, which are not feasible given the available budget. Furthermore, retaining this value is necessary to reproduce the optimization process as originally executed. This type of manual error is a consequence of a limitation of the artifact and is also mentioned in [architecture_overview.md](architecture_overview.md).

### 2.3. Pareto Set
The following configurations and objectives constitute the final Pareto set obtained after completing the SAEA optimization process.

From this set, the set-level metrics reported in Section 6.3 of the thesis are derived.

_Accuracy_, _runtime_, and _cost_ are reported as averages over three executions using different generator seeds and COCO class/prompt sets, following the repeated-experiment procedure described in Section 5.4.1. The class-specific prompts are reported in Table 36 of Appendix E.2.

The outputs of the pipeline executions, from which objective values are extracted, are available in `/results/R2/repeated_observations`.

|Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|$\mu \pm \sigma$ Accuracy|$\mu \pm \sigma$ Runtime|$\mu \pm \sigma$ Cost|Accuracy (1)|Runtime (1)|Cost (1)|Accuracy (2)|Runtime (2)|Cost (2)|Accuracy (3)|Runtime (3)|Cost (3)|Instance waiting time (1)|Instance waiting time (2)|Instance waiting time (3)|Cost Explorer est. ($)
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
10|512|DDIM|50|4|3|g6e.xlarge|16|3|g6e.4xlarge|4|EFS bursting|0.292 ± 0.066|796.527 ± 2.91|1.301 ± 0.002|0.321|798.460|1.300|0.339|793.180|1.299|0.217|797.940|1.303|||
10|640|DPM|75|16|3|g6e.4xlarge|16|3|g6e.4xlarge|1|EBS gp3|0.358 ± 0.066|1063.497 ± 12.873|1.203 ± 0.014|0.360|1048.650|1.187|0.424|1070.290|1.211|0.291|1071.550|1.212|||
4|512|UNIPC|50|4|1|g5.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.318 ± 0.053|942.05 ± 53.977|0.388 ± 0.014|0.343|957.120|0.401|0.354|986.890|0.390|0.258|882.140|0.374|||
25|512|Euler|100|8|1|g5.2xlarge|4|2|g6.xlarge|2|EFS bursting|0.378 ± 0.057|1316.017 ± 33.206|0.732 ± 0.001|0.408|1292.000|0.731|0.413|1353.910|0.731|0.312|1302.140|0.733|||
10|512|DPM|50|8|0|g4dn.2xlarge|4|2|g6.xlarge|1|EBS io2|0.344 ± 0.034|1051.52 ± 7.884|0.63 ± 0.004|0.345|1047.760|0.628|0.378|1060.580|0.635|0.309|1046.220|0.627||||0.513
10|640|DPM|75|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.348 ± 0.04|2058.34 ± 58.709|0.456 ± 0.007|0.393|2002.850|0.448|0.336|2119.810|0.461|0.315|2052.360|0.458|||
10|640|DPM|50|4|3|g6e.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.329 ± 0.03|968.65 ± 15.049|0.555 ± 0.009|0.342|955.810|0.548|0.351|964.930|0.552|0.295|985.210|0.565||||0.547
10|512|DPM|75|4|0|g4dn.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.35 ± 0.054|1516.49 ± 28.392|0.347 ± 0.006|0.361|1542.450|0.352|0.398|1520.850|0.347|0.291|1486.170|0.341|||
10|512|DPM|50|4|0|g4dn.xlarge|4|0|g4dn.xlarge|1|EBS gp3|0.338 ± 0.04|1187.747 ± 69.583|0.231 ± 0.007|0.338|1167.890|0.231|0.378|1265.100|0.238|0.298|1130.250|0.224|||
10|640|DPM|75|8|0|g4dn.2xlarge|8|0|g4dn.2xlarge|3|EFS bursting|0.348 ± 0.04|1419.693 ± 9.085|0.709 ± 0.008|0.393|1429.320|0.702|0.336|1411.270|0.718|0.315|1418.490|0.707||99||0.713
10|512|DPM|75|4|3|g6e.xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.368 ± 0.052|1161.793 ± 182.949|0.598 ± 0.006|0.361|1057.370|0.594|0.424|1054.970|0.594|0.320|1373.040|0.605|||
10|640|DPM|100|4|3|g6e.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.377 ± 0.055|1597 ± 22.944|0.669 ± 0.007|0.391|1606.760|0.671|0.424|1570.790|0.661|0.317|1613.450|0.674||||0.666
10|640|DPM|75|8|0|g4dn.2xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.348 ± 0.04|1982.76 ± 11.301|0.543 ± 0.003|0.393|1986.430|0.544|0.336|1970.080|0.540|0.315|1991.770|0.546|||
10|512|DPM|75|4|3|g6e.xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.368 ± 0.052|1119.233 ± 30.712|0.499 ± 0.002|0.361|1136.230|0.498|0.424|1137.690|0.498|0.320|1083.780|0.501||||0.503
10|512|DPM|75|8|2|g6.2xlarge|8|0|g4dn.2xlarge|1|EBS gp3|0.362 ± 0.046|1199.287 ± 14.02|0.388 ± 0.004|0.386|1215.34|0.393|0.392|1189.45|0.385|0.309|1193.070|0.387||||0.383
10|512|DPM|75|8|2|g6.2xlarge|16|3|g6e.4xlarge|4|EFS bursting|0.328 ± 0.062|911.003 ± 2.431|1.095 ± 0.003|0.338|909.57|1.094|0.383|913.810|1.099|0.261|909.630|1.092|||
10|512|Euler|100|8|1|g5.2xlarge|4|3|g6e.xlarge|4|EFS bursting|0.391 ± 0.052|1108.157 ± 30.725|1.115 ± 0.043|0.401|1094.93|1.076|0.438|1086.260|1.160|0.335|1143.280|1.109|||
10|512|DPM|75|8|2|g6.2xlarge|8|3|g6e.2xlarge|4|EFS bursting|0.328 ± 0.062|959.743 ± 12.434|0.982 ± 0.019|0.338|949.67|0.997|0.383|973.640|0.990|0.261|955.920|0.960||||0.960
10|512|Euler|75|16|2|g6.4xlarge|16|3|g6e.4xlarge|4|EFS bursting|0.355 ± 0.048|931.85 ± 30.002|1.263 ± 0.056|0.378|900.19|1.228|0.387|935.500|1.327|0.301|959.860|1.233||424|655|1.280
10|512|Euler|100|8|1|g5.2xlarge|4|2|g6.xlarge|4|EFS bursting|0.386 ± 0.047|1103.083 ± 11.427|0.875 ± 0.033|0.399|1115.62|0.86|0.426|1100.380|0.852|0.334|1093.250|0.912||||0.943

## 2.4. Reproducibility issues
Since the optimization process was developed, fixed, corrected, and adapted while optimization was already underway, minor errors occurred during measurement collection and optimization submission, which undermined the "clean" reproducibility of the joint optimization run with the current source code version. In particular, these problems arose from the implementation of the elimination of duplicate candidates - in order to avoid increasing the number of function evaluations with duplicate measurements - carried out during the process. However, once the error was discovered through the reproducibility tests, it was no longer possible to repeat the process perfectly because the available budget had been exhausted.

The following instructions should be followed to ensure the reproducibility of the joint optimization process corresponding to the results reported above:
- allow duplicates up to generation 4 by using the parameter `--duplicates-reproducibility` at startup (as already reported in the example command in [running_optimization_processes.md](running_optimization_processes.md))
- at generation 6, manually add the duplicate at the second-to-last position in the candidate file `candidates_evaluated_6.csv`: `10,512,3,UNIPC,100,8,0,g4dn.2xlarge,8,0,g4dn.2xlarge,1,1,EBS gp3,TRUE,0,0.37105419,1535.126348,0.722652339,0.379,1832.07,0.504`


## 3. SAEA model-only optimization
This refers to Section 6.3.1 of the thesis.

Samples are collected using LHS for the initial iteration of data collection, followed by the execution of SAEA.

### 3.1. Initial population
The outputs of the pipeline executions are available in `/results/B1/initial_observations`.

- Seed: 49858

Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|Accuracy (mAP)|Runtime (s)|Cost ($)|Instance availability waiting time
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
100|640|Euler|75|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.341|2576.68|2.621|
50|256|DDIM|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.258|921.78|0.843|
25|640|DPM|75|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.362|1579.82|1.429|2,711.00
25|640|UNIPC|75|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.309|1533.20|2.176|2,596.00
4|512|Euler|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.373|866.24|0.752|
10|512|DDIM|75|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.373|1150.45|1.007|
10|256|UNIPC|75|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.265|863.10|0.750|
100|256|Euler|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.260|1015.62|1.016|
50|512|DDIM|75|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.358|1438.38|1.397|
4|512|DPM|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.340|816.81|1.096|444.00
10|640|DPM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.364|1627.64|1.466|
25|256|UNIPC|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.229|778.17|0.743|
4|640|Euler|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.356|1503.49|1.331|
50|256|DPM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.243|1255.82|1.158|
25|640|Euler|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.402|1990.09|1.799|
100|256|DPM|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.260|1061.93|1.016|554
100|512|DDIM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.376|2359.23|2.369|
50|640|DDIM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.422|2431.46|2.314|1,319.00
10|256|UNIPC|75|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.265|863.10|0.750|
4|512|UNIPC|75|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.365|1076.57|0.923|

### 3.2. Candidates
Candidates are proposed through surrogate-model exploration and evaluated on the cloud provider to retrain the models.  
The outputs of the pipeline executions, from which objective values are extracted, are available in `/results/B1/candidates_observations`.

Gen|Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|Accuracy (mAP)|Runtime (s)|Cost ($)|Instance availability waiting time
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
1|25|640|DDIM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.393|1945.81|1.813|
1|10|256|UNIPC|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.261|835.66|0.677|
2|100|512|DDIM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.376|2420.82|2.390|560.00
3|4|640|DDIM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.294|1555.43|1.329|
3|25|512|DDIM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.319|1557.80|1.391|
3|50|512|DDIM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.385|1889.41|1.713|190.00
4|50|512|Euler|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.340|1762.74|1.699|
5|50|640|DDIM|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.300|1396.10|1.320|
6|25|640|DPM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.402|1928.03|1.790|
7|25|640|Euler|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.402|1960.96|1.765|
7|50|640|DPM|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.401|2413.39|2.275|
8|25|640|UNIPC|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.381|1977.68|1.782|

### 3.3. Pareto Set
The following configurations and objectives constitute the final Pareto set obtained after completing the SAEA optimization process.

From this set, the set-level metrics reported in Section 6.3 of the thesis are derived.

_Accuracy_, _runtime_, and _cost_ are reported as averages over three executions using different generator seeds and COCO class/prompt sets, following the repeated-experiment procedure described in Section 5.4.1. The class-specific prompts are reported in Table 36 of Appendix E.2.

The outputs of the pipeline executions, from which objective values are extracted, are available in `/results/B1/repeated_observations`.

|Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|$\mu \pm \sigma$ Accuracy|$\mu \pm \sigma$ Runtime|$\mu \pm \sigma$ Cost|Accuracy (1)|Runtime (1)|Cost (1)|Accuracy (2)|Runtime (2)|Cost (2)|Accuracy (3)|Runtime (3)|Cost (3)|Instance waiting time (1)|Instance waiting time (2)|Instance waiting time (3)
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
4|512|Euler|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.352 ± 0.055|867.357 ± 50.174|0.773 ± 0.029|0.373|866.240|0.752|0.393|918.080|0.806|0.290|817.750|0.761|||
4|512|DPM|50|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.333 ± 0.048|912.143 ± 168.755|0.868 ± 0.197|0.340|816.810|1.096|0.378|812.630|0.756|0.282|1106.990|0.753|||243

## 4. SAEA cloud-only optimization
This refers to Section 6.3.2 of the thesis.

Samples are collected using LHS for the initial iteration of data collection, followed by the execution of SAEA.

### 4.1. Initial population
The outputs of the pipeline executions are available in `/results/B2/initial_observations`.

- Seed: 50204

Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|Accuracy (mAP)|Runtime (s)|Cost ($)|Instance availability waiting time
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
25|512|Euler|100|32|3|g6e.8xlarge|4|3|g6e.xlarge|1|EBS gp3|0.305|1239.69|2.394|563.00
25|512|Euler|100|8|0|g4dn.2xlarge|32|3|g6e.8xlarge|3|EFS bursting|0.378|1554.75|1.791|
25|512|Euler|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|4|S3 Standard|0.326|3785.28|3.667|1,156.00
25|512|Euler|100|8|3|g6e.2xlarge|32|3|g6e.8xlarge|1|EBS gp3|0.305|1246.55|1.552|2,238.00
25|512|Euler|100|16|3|g6e.4xlarge|16|2|g6.4xlarge|4|S3 Standard|0.351|3907.38|3.166|
25|512|Euler|100|4|0|g4dn.xlarge|8|1|g5.2xlarge|1|S3 Standard|0.381|5027.63|1.801|
25|512|Euler|100|32|2|g6.8xlarge|8|3|g6e.2xlarge|1|S3 Standard|0.359|4103.57|3.260|
25|512|Euler|100|8|1|g5.2xlarge|4|2|g6.xlarge|2|EFS bursting|0.408|1342.56|0.727|
25|512|Euler|100|16|0|g4dn.4xlarge|16|1|g5.4xlarge|3|S3 Standard|0.381|3955.74|3.284|559.00
25|512|Euler|100|16|1|g5.4xlarge|4|2|g6.xlarge|4|EFS bursting|0.408|1182.85|1.234|424.00
25|512|Euler|100|8|0|g4dn.2xlarge|8|0|g4dn.2xlarge|2|EFS bursting|0.361|2044.12|0.834|
25|512|Euler|100|8|2|g6.2xlarge|16|2|g6.4xlarge|1|EBS io2|0.362|1713.65|1.201|
25|512|Euler|100|16|0|g4dn.4xlarge|4|0|g4dn.xlarge|2|EFS bursting|0.361|2040.32|1.136|
25|512|Euler|100|8|3|g6e.2xlarge|4|3|g6e.xlarge|1|S3 Standard|0.305|3686.27|2.636|
25|512|Euler|100|4|1|g5.xlarge|16|1|g5.4xlarge|3|EFS bursting|0.342|1507.70|1.058|
25|512|Euler|100|4|2|g6.xlarge|4|3|g6e.xlarge|2|EFS bursting|0.359|1483.56|0.898|
25|512|Euler|100|16|1|g5.4xlarge|4|3|g6e.xlarge|2|S3 Standard|0.382|3571.47|2.777|
25|512|Euler|100|4|1|g5.xlarge|8|2|g6.2xlarge|1|S3 Standard|0.408|3988.87|1.515|
25|512|Euler|100|4|0|g4dn.xlarge|16|3|g6e.4xlarge|1|EBS gp3|0.378|2573.17|1.031|
25|512|Euler|100|8|1|g5.2xlarge|32|0|g4dn.8xlarge|1|S3 Standard|0.326|4161.64|3.001|
25|512|Euler|100|16|2|g6.4xlarge|16|0|g4dn.4xlarge|1|EBS gp3|0.356|1933.57|0.897|
25|512|Euler|100|16|0|g4dn.4xlarge|4|2|g6.xlarge|2|EFS bursting|0.375|1755.02|1.121|
25|512|Euler|100|8|1|g5.2xlarge|32|3|g6e.8xlarge|4|S3 Standard|0.382|3451.01|5.704|
25|512|Euler|100|16|1|g5.4xlarge|32|2|g6.8xlarge|2|EFS bursting|0.408|1390.18|1.188|619.00
25|512|Euler|100|16|3|g6e.4xlarge|8|2|g6.2xlarge|4|S3 Standard|0.351|3790.55|2.749|
25|512|Euler|100|16|2|g6.4xlarge|8|1|g5.2xlarge|4|S3 Standard|0.320|3802.17|2.345|180.00
25|512|Euler|100|4|3|g6e.xlarge|16|3|g6e.4xlarge|2|EFS bursting|0.305|1206.10|1.342|
25|512|Euler|100|32|1|g5.8xlarge|4|2|g6.xlarge|1|EFS bursting|0.408|1652.08|1.026|299.00
25|512|Euler|100|8|2|g6.2xlarge|4|0|g4dn.xlarge|1|EFS bursting|0.356|2027.33|0.557|
25|512|Euler|100|4|2|g6.xlarge|32|0|g4dn.8xlarge|2|S3 Standard|0.326|3921.49|3.786|

### 4.2. Candidates
Candidates are proposed through surrogate-model exploration and evaluated on the cloud provider to retrain the models.  
The outputs of the pipeline executions, from which objective values are extracted, are available in `/results/B2/candidates_observations`.

Gen|Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|Accuracy (mAP)|Runtime (s)|Cost ($)|Instance availability waiting time
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
0|25|512|Euler|100|4|1|g5.xlarge|8|2|g6.2xlarge|4|EFS bursting|0.408|1289.17|1.035|
4|25|512|Euler|100|8|1|g5.2xlarge|4|2|g6.xlarge|4|EFS bursting|0.408|1196.03|1.001|
5|25|512|Euler|100|8|1|g5.2xlarge|4|1|g5.xlarge|4|EFS bursting|0.342|1220.39|1.080|

### 4.3. Pareto Set
The following configurations and objectives constitute the final Pareto set obtained after completing the SAEA optimization process.

From this set, the set-level metrics reported in Section 6.3 of the thesis are derived.

_Accuracy_, _runtime_, and _cost_ are reported as averages over three executions using different generator seeds and COCO class/prompt sets, following the repeated-experiment procedure described in Section 5.4.1. The class-specific prompts are reported in Table 36 of Appendix E.2.

The outputs of the pipeline executions, from which objective values are extracted, are available in `/results/B2/repeated_observations`.

|Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|$\mu \pm \sigma$ Accuracy|$\mu \pm \sigma$ Runtime|$\mu \pm \sigma$ Cost|Accuracy (1)|Runtime (1)|Cost (1)|Accuracy (2)|Runtime (2)|Cost (2)|Accuracy (3)|Runtime (3)|Cost (3)|Instance waiting time (1)|Instance waiting time (2)|Instance waiting time (3)
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
25|512|Euler|100|8|1|g5.2xlarge|4|2|g6.xlarge|2|EFS bursting|0.378 ± 0.057|1342.557 ± 39.545|0.74 ± 0.011|0.408|1342.560|0.727|0.413|1303.010|0.743|0.312|1382.100|0.749|||
25|512|Euler|100|16|1|g5.4xlarge|4|2|g6.xlarge|4|EFS bursting|0.378 ± 0.057|1310.413 ± 123.454|1.284 ± 0.043|0.408|1182.850|1.234|0.413|1319.090|1.310|0.312|1429.300|1.308||434|
25|512|Euler|100|8|2|g6.2xlarge|4|0|g4dn.xlarge|1|EFS bursting|0.394 ± 0.063|1998.657 ± 43.874|0.553 ± 0.006|0.356|2027.330|0.557|0.467|2020.490|0.557|0.360|1948.150|0.546|||
25|512|Euler|100|8|1|g5.2xlarge|4|2|g6.xlarge|4|EFS bursting|0.378 ± 0.057|1172.073 ± 23.733|1.026 ± 0.037|0.408|1196.030|1.001|0.413|1171.620|1.068|0.312|1148.570|1.008||180|

## 5. Practitioner baseline
The following table reports the average accuracy, runtime, and cost of the Practitioner baseline (Section 5.5.1) over three executions using different generator seeds, COCO classes, and prompts, as described in Section 5.4.1. The class-specific prompts are reported in Table 36 of Appendix E.2.

The outputs of the pipeline executions, from which objective values are extracted, are available in `/results/practitioner_baseline_aws`.

|Nr. inference steps|Res|Scheduler|Generated images|Gen. vCPUs|Gen. GPU type|Gen. instance|Eval. vCPUs|Eval. GPU type|Eval. instance|Compute units|Storage|$\mu \pm \sigma$ Accuracy|$\mu \pm \sigma$ Runtime|$\mu \pm \sigma$ Cost|Accuracy (1)|Runtime (1)|Cost (1)|Accuracy (2)|Runtime (2)|Cost (2)|Accuracy (3)|Runtime (3)|Cost (3)
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
25|512|Euler|100|16|1|g5.4xlarge|32|0|g4dn.8xlarge|2|EFS bursting|0.357 ± 0.039|1504.022 ± 52.252|1.381 ± 0.022|0.326|1486.00|1.381|0.400|1562.90|1.403|0.344|1463.17|1.359

## 6. Platform-dependent surrogate predictions
The thesis results and the outputs in this document were generated on the following reference environment:

- **OS:** Ubuntu 24.04.1 LTS
- **CPU:** Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz

With identical scikit-learn version, training data, and random seeds, the cost predictions produced by the `RandomForestRegressor` can differ slightly on another CPU or operating system. The observed discrepancy is a floating-point rounding effect in the scikit-learn surrogate prediction path. It was observed both on Windows 11, even when using the same CPU model, and on Amazon Linux 2023.12.20260930 with an Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz.

The prediction differences are small and generally lead to approximately the same candidate configurations. However, the surrogate predictions are used for ranking and selection at every optimization step, so a small cost difference can change a tie or a ranking decision and consequently alter later generations, measurements, and checkpoints. The optimization process therefore cannot be reproduced perfectly across these environments, even when the seeds, input data, and package versions match.

For an exact reproduction of the reported experimental process, use the reference Ubuntu/CPU combination above, together with the same Python and dependency versions and the documented seeds. WSL2 or a Linux container can provide a compatible Linux userspace, but they do not guarantee the reference CPU or bit-identical floating-point behavior. Reproducing on another CPU or OS should be understood as an approximate replication: compare candidate sets and Pareto fronts rather than expecting identical intermediate predictions, generations, or logs.