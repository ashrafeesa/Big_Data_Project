@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Stopping HDFS containers cleanly before backup...
docker compose down
if errorlevel 1 (
    echo Failed to stop containers. Make sure Docker Desktop is running.
    pause
    exit /b 1
)

if not exist "hdfs_backup" mkdir "hdfs_backup"

echo [2/4] Backing up docker_namenode_data volume...
docker run --rm -v docker_namenode_data:/from -v "%~dp0hdfs_backup:/to" alpine sh -c "cd /from && tar czf /to/namenode_data.tar.gz ."
if errorlevel 1 (
    echo Failed to back up docker_namenode_data. Run "docker volume ls" to verify the volume name.
    pause
    exit /b 1
)

echo [3/4] Backing up docker_datanode_data volume...
docker run --rm -v docker_datanode_data:/from -v "%~dp0hdfs_backup:/to" alpine sh -c "cd /from && tar czf /to/datanode_data.tar.gz ."
if errorlevel 1 (
    echo Failed to back up docker_datanode_data. Run "docker volume ls" to verify the volume name.
    pause
    exit /b 1
)

echo [4/4] Starting HDFS containers again...
docker compose up -d

echo.
echo Backup complete! Files saved in "%~dp0hdfs_backup":
dir "%~dp0hdfs_backup\*.tar.gz"
echo.
echo IMPORTANT: GitHub rejects individual files larger than 100 MB (104,857,600 bytes).
echo If either .tar.gz file is over 100 MB, uncomment "docker/hdfs_backup/*.tar.gz" in .gitignore
echo and upload the .tar.gz files via a GitHub Release or Google Drive instead of git push.
pause
