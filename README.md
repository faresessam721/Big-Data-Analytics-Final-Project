## 1. PROJECT OVERVIEW  
In this project, will design, implement, and evaluate an end-to-end Big Data Analytics solution using Python and distributed processing technologies. The project address a meaningful real-world problem using a large-scale dataset. we built a data processing pipeline, performed analytics, extracted meaningful insights, and provided data-driven recommendations. 

## 2. PROJECT PHASES 
### Phase 1 — Problem Definition, Dataset Acquisition & Storage 
• Defined a clear real-world problem and explained its significance. 
• Identified 5 analytical questions the project aims to answer. 
• Acquired a suitable dataset from Kaggle the NYC-taxi.
• Discussed the relevance of the Five Vs of Big Data to the selected dataset. 
• Stored the dataset in HDFS and document its storage structure. 

### Phase 2 — Distributed Data Processing & Exploratory Data Analysis 
• Implemented data cleaning and preprocessing using PySpark DataFrames. 
• Handled missing values, duplicates, invalid records, inconsistencies, and outliers where applicable and perform feature engineering where relevant. 
• Used PySpark DataFrames and Spark SQL for exploratory data analysis and apply aggregations, filtering, joins, statistical analysis, and relevant transformations. 
• Created visualizations using Python libraries and interpret the results. 

### Phase 3 — Distributed Processing & Performance Evaluation 
• Implemented the same analytical task using two different approaches: Hadoop MapReduce: Use Hadoop Streaming with Python, implement Mapper and Reducer, use a Combiner where appropriate, and execute the job using HDFS. PySpark: Implement the same task using PySpark DataFrames or Spark SQL, and apply distributed transformations and aggregations. 
• Performance Comparison: compared the correctness and execution time of both implementations, then compare Pandas, Hadoop MapReduce, PySpark RDDs, and PySpark DataFrames using the same task. Used equivalent datasets and workloads. Sampling is allowed when necessary, provided its limitations are documented. Tested different input sizes where feasible to examine scalability. Presented and interpret the results using comparison tables or charts. 

### Phase 4 — Advanced Analytics 
• Machine Learning using MLlib: Defined a relevant machine learning problem, prepared features using PySpark MLlib, implemented and compared at least two suitable algorithms, evaluate the models using appropriate metrics, and interpret the results. 
Real-Time Analytics using Structured Streaming: Implemented a simulated real-time data ingestion pipeline using Spark Structured Streaming, applied streaming transformations and aggregations, performed at least one window-based analysis, displayed and measured processing latency and interpret the results. 


## How to run it:
1-after you get the data run the jupter notebook from notebooks folder this will do the cleaning.
2-open the powershell in the project folder and run this command:python benchmark/src/benchmark_runner.py to run the benchmark.
3-the ML part run the python script in ml folder.
