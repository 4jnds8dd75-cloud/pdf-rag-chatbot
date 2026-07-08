# PDF RAG Chatbot - 자동 배포 스크립트 (Render)
# 실행: PowerShell에서 우클릭 > "PowerShell로 실행" 또는 .\deploy.ps1

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  PDF RAG 챗봇 - 자동 배포 스크립트" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 1. Git 확인
Write-Host "[1/5] Git 확인 중..." -ForegroundColor Yellow
try {
    git --version | Out-Null
    Write-Host "  Git 설치 확인" -ForegroundColor Green
} catch {
    Write-Host "  Git이 설치되어 있지 않습니다. 설치 중..." -ForegroundColor Red
    winget install --id Git.Git -e --source winget
    Write-Host "  Git 설치 완료. 터미널을 재시작한 뒤 다시 실행하세요." -ForegroundColor Yellow
    exit
}

# 2. GitHub CLI 확인
Write-Host "[2/5] GitHub CLI 확인 중..." -ForegroundColor Yellow
$ghInstalled = $false
try {
    gh --version | Out-Null
    $ghInstalled = $true
    Write-Host "  GitHub CLI 설치 확인" -ForegroundColor Green
} catch {
    Write-Host "  GitHub CLI가 없습니다. 설치 중..." -ForegroundColor Yellow
    winget install --id GitHub.cli -e --source winget
    Write-Host ""
    Write-Host "  GitHub CLI 설치 완료. 터미널을 재시작한 뒤 다시 실행하세요." -ForegroundColor Yellow
    exit
}

# 3. GitHub 로그인
Write-Host "[3/5] GitHub 로그인 확인 중..." -ForegroundColor Yellow
$authStatus = gh auth status 2>&1
if ($authStatus -match "Logged in") {
    Write-Host "  GitHub 로그인 확인" -ForegroundColor Green
} else {
    Write-Host "  GitHub 로그인이 필요합니다. 브라우저가 열립니다..." -ForegroundColor Yellow
    gh auth login
}

# 4. Git 저장소 초기화 및 푸시
Write-Host "[4/5] GitHub 저장소 생성 및 코드 푸시 중..." -ForegroundColor Yellow

if (-not (Test-Path ".git")) {
    git init
    Write-Host "  Git 초기화 완료" -ForegroundColor Green
}

git add .
$commitResult = git commit -m "deploy: initial commit" 2>&1
if ($commitResult -match "nothing to commit") {
    Write-Host "  커밋할 변경사항 없음 (이미 최신)" -ForegroundColor Green
} else {
    Write-Host "  커밋 완료" -ForegroundColor Green
}

# 저장소 이름
$RepoName = "pdf-rag-chatbot"

# 이미 remote가 있는지 확인
$remoteUrl = git remote get-url origin 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "  기존 원격 저장소에 푸시 중: $remoteUrl" -ForegroundColor Green
    git push
} else {
    Write-Host "  GitHub에 새 저장소 생성 중: $RepoName" -ForegroundColor Yellow
    gh repo create $RepoName --public --source=. --remote=origin --push
    Write-Host "  저장소 생성 및 푸시 완료" -ForegroundColor Green
}

# 저장소 URL 가져오기
$repoUrl = gh repo view --json url -q ".url" 2>&1
Write-Host ""
Write-Host "  GitHub 저장소: $repoUrl" -ForegroundColor Cyan

# 5. Render 배포 안내
Write-Host ""
Write-Host "[5/5] Render 배포 안내" -ForegroundColor Yellow
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Render 배포 방법 (무료, 3분 소요)" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  1. 아래 URL을 브라우저에서 열어주세요:" -ForegroundColor White
Write-Host "     https://render.com" -ForegroundColor Cyan
Write-Host ""
Write-Host "  2. GitHub 계정으로 회원가입/로그인" -ForegroundColor White
Write-Host ""
Write-Host "  3. [New +] > [Web Service] 클릭" -ForegroundColor White
Write-Host ""
Write-Host "  4. GitHub 저장소 연결:" -ForegroundColor White
Write-Host "     $repoUrl" -ForegroundColor Cyan
Write-Host ""
Write-Host "  5. 설정 확인 (render.yaml이 자동 감지됨):" -ForegroundColor White
Write-Host "     - Name: pdf-rag-chatbot" -ForegroundColor Gray
Write-Host "     - Runtime: Python" -ForegroundColor Gray
Write-Host "     - Build: pip install -r requirements.txt" -ForegroundColor Gray
Write-Host "     - Start: streamlit run app.py ..." -ForegroundColor Gray
Write-Host ""
Write-Host "  6. [Environment] 탭에서 API 키 입력 (선택):" -ForegroundColor White
Write-Host "     OPENAI_API_KEY  = sk-..." -ForegroundColor Gray
Write-Host "     COHERE_API_KEY  = ..." -ForegroundColor Gray
Write-Host "     TAVILY_API_KEY  = tvly-..." -ForegroundColor Gray
Write-Host ""
Write-Host "  7. [Create Web Service] 클릭 → 3~5분 후 배포 완료!" -ForegroundColor White
Write-Host ""
Write-Host "  배포 완료 후 URL 형식:" -ForegroundColor White
Write-Host "  https://pdf-rag-chatbot.onrender.com" -ForegroundColor Cyan
Write-Host ""
Write-Host "  ※ 무료 플랜은 15분 비활성화 후 슬립됩니다." -ForegroundColor DarkGray
Write-Host "    첫 접속 시 30초~1분 대기가 있을 수 있습니다." -ForegroundColor DarkGray
Write-Host ""

# 브라우저 자동 오픈
$openBrowser = Read-Host "지금 Render 사이트를 열까요? (y/n)"
if ($openBrowser -eq "y" -or $openBrowser -eq "Y") {
    Start-Process "https://render.com/deploy?repo=$repoUrl"
}

Write-Host ""
Write-Host "완료! 위 단계를 따라 Render에서 배포하세요." -ForegroundColor Green
Write-Host ""
