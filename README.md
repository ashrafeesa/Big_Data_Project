# Big Data Analysis Project (Hadoop HDFS)

This project runs a Hadoop HDFS cluster (`namenode` + `datanode`) using Docker Compose (`docker/docker-compose.yml`).

## Phase 1 Hand-off: Export & Push to GitHub

1. **Back up the HDFS volumes** by running `docker\backup_hdfs.bat` (or double-clicking it).
   - This stops the containers cleanly, exports `namenode_data` and `datanode_data` to `docker/hdfs_backup/*.tar.gz`, and restarts HDFS.
2. **Check the `.tar.gz` file sizes**:
   - GitHub allows individual files up to **100 MB**.
   - If either `.tar.gz` file is over 100 MB, uncomment `docker/hdfs_backup/*.tar.gz` in `.gitignore` and upload those `.tar.gz` files to a **GitHub Release** (up to 2 GB per file) or Google Drive.
3. **Push this folder to GitHub**:
   ```bat
   git init
   git add .
   git commit -m "Phase 1: Hadoop HDFS setup and data backup"
   git branch -M main
   git remote add origin https://github.com/ashrafeesa/Big_Data_Project.git
   git push -u origin main
   ```

## Teammate Setup: Restore HDFS & Continue Work

1. **Clone the repository**:
   ```bat
   git clone https://github.com/ashrafeesa/Big_Data_Project.git
   cd Big_Data_Project
   ```
2. *(Only if backups were shared separately due to >100 MB size)* Download `namenode_data.tar.gz` and `datanode_data.tar.gz` and place them in `docker/hdfs_backup/`.
3. **Restore the HDFS volumes and start Hadoop** by running `docker\restore_hdfs.bat`.
4. Verify HDFS is running:
   - NameNode Web UI: http://localhost:9870
   - Check HDFS files:
     ```bat
     docker exec namenode hdfs dfs -ls -R /
     ```
