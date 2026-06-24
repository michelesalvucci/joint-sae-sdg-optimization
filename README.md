# Joint SAE-based optimization of model and cloud parameters for Diffusion-based Synthetic Dataset Generation

# Core outputs
## 1. Preliminary sampling
This refers to Appendix C of the thesis.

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

## 2. AWS joint SAEA online optimization
This refers to Section 6.3 of the thesis.

### 2.1. Initial population
This refers to Section 5.3.4 and 6.3 of the thesis

Samples are collected using LHS for the initial iteration of data collection, followed by the execution of SAEA. The outputs of the pipeline executions are available in `/results/R2/observations`.

- Seed: 550284
- Oversampling: 76 samples to obtain 45 feasible configurations, which are used to initially train the Random Forest surrogate model before starting the genetic algorithm optimization process.
- Expended budget: 91.25$.
- Provider: AWS.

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
Candidates proposed by the surrogate models exploration and measured on the cloud provider to re-train the models. The outputs of the pipeline executions, from which the objective values are extracted, are available in `/results/R2/observations`.

- Expended budget: TODO.
- Provider: AWS.

TODO

### 2.3. Pareto Set
The following configurations and their objectives were extracted as the final Pareto set after the completion of the SAEA optimizaiton process. On this set, the Hypervolume reported in Section 6.3 of the thesis is extracted.

TODO

## 3. AWS cloud-only SAEA online optimization
Section 6.4.2

### 3.1. Initial population

### 3.2. Candidates

### 3.3. Pareto Set

## 4. AWS model-only SAEA online optimization
Section 6.4.1

### 4.1. Initial population

### 4.2. Candidates

### 4.3. Pareto Set

## 5. AWS joint SAEA offline optimization - Repeat 1

### 5.1. Pareto Set (AWS-validated)

## 6. AWS joint SAEA offline optimization - Repeat 2

### 6.1. Pareto Set (AWS-validated)

## 7. AWS cloud-only SAEA offline optimization

### 7.1. Pareto Set (AWS-validated)

## 8. AWS cloud-only Bayesian offline optimization

### 8.1. Pareto Set (AWS-validated)

## 9. Azure joint SAEA online optimization

### 9.1. Initial population

### 9.2. Candidates

### 9.3. Pareto set

## 3. Azure cloud-only SAEA online optimization
### 3.1. Initial population

### 3.2. Candidates

### 3.3. Pareto Set

## 4. Azure model-only SAEA online optimization
### 4.1. Initial population

### 4.2. Candidates

### 4.3. Pareto Set
