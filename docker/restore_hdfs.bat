@echo off
setlocal
cd /d "%~dp0"

if not exist "hdfs_backup\namenode_data.tar.gz" (
    echo Missing file: "%~dp0hdfs_backup\namenode_data.tar.gz"
    echo If the backup files were shared via GitHub Releases or Drive, place them in "%~dp0hdfs_backup\" first.
    pause
    exit /b 1
)
if not exist "hdfs_backup\datanode_data.tar.gz" (
    echo Missing file: "%~dp0hdfs_backup\datanode_data.tar.gz"
    echo If the backup files were shared via GitHub Releases or Drive, place them in "%~dp0hdfs_backup\" first.
    pause
    exit /b 1
)

echo [1/4] Initializing Docker Compose network and volumes...
docker compose down
docker compose up --no-start
if errorlevel 1 (
    echo Failed to initialize Docker Compose services. Make sure Docker Desktop is running.
    pause
    exit /b 1
)

echo [2/4] Restoring docker_namenode_data volume...
docker run --rm -v docker_namenode_data:/to -v "%~dp0hdfs_backup:/from" alpine sh -c "cd /to && rm -rf * .[!.]* 2>/dev/null; tar xzf /from/namenode_data.tar.gz"
if errorlevel 1 (
    echo Failed to restore docker_namenode_data.
    pause
    exit /b 1
)

echo [3/4] Restoring docker_datanode_data volume...
docker run --rm -v docker_datanode_data:/to -v "%~dp0hdfs_backup:/from" alpine sh -c "cd /to && rm -rf * .[!.]* 2>/dev/null; tar xzf /from/datanode_data.tar.gz"
if errorlevel 1 (
    echo Failed to restore docker_datanode_data.
    pause
    exit /b 1
)

echo [4/4] Starting HDFS containers...
docker compose up -d
if errorlevel 1 (
    echo Failed to start HDFS containers.
    pause
    exit /b 1
)

echo.
echo Restore complete! NameNode UI should be available at http://localhost:9870
pause
