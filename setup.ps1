# Setup Script for MM-Eval
# Run this script once to set up all dependencies

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "MM-Eval Setup Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Step 1: Install Python packages
Write-Host "[1/4] Installing Python packages..." -ForegroundColor Yellow
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error installing packages. Please check your Python environment." -ForegroundColor Red
    exit 1
}
Write-Host "✓ Python packages installed" -ForegroundColor Green
Write-Host ""

# Step 2: Download spaCy model
Write-Host "[2/4] Downloading spaCy English model..." -ForegroundColor Yellow
python -m spacy download en_core_web_sm
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error downloading spaCy model." -ForegroundColor Red
    exit 1
}
Write-Host "✓ spaCy model downloaded" -ForegroundColor Green
Write-Host ""

# Step 3: Download roberta_stopwords.txt
Write-Host "[3/5] Downloading roberta_stopwords.txt..." -ForegroundColor Yellow
if (Test-Path "roberta_stopwords.txt") {
    Write-Host "  File already exists, skipping..." -ForegroundColor Gray
} else {
    try {
        Invoke-WebRequest -Uri "https://raw.githubusercontent.com/shmsw25/FActScore/main/roberta_stopwords.txt" -OutFile "roberta_stopwords.txt"
        Write-Host "✓ roberta_stopwords.txt downloaded" -ForegroundColor Green
    } catch {
        Write-Host "Error downloading roberta_stopwords.txt" -ForegroundColor Red
        Write-Host "Please download manually from: https://raw.githubusercontent.com/shmsw25/FActScore/main/roberta_stopwords.txt" -ForegroundColor Yellow
        exit 1
    }
}
Write-Host ""

# Step 4: Download demo files
Write-Host "[4/5] Downloading demonstration files..." -ForegroundColor Yellow
if (Test-Path ".cache\factscore\demos\demons.json") {
    Write-Host "  Demo files already exist, skipping..." -ForegroundColor Gray
} else {
    try {
        # Install gdown if not already installed
        python -m pip install gdown --quiet
        
        # Download demos.zip from Google Drive
        python -m gdown "1IseEAflk1qqV0z64eM60Fs3dTgnbgiyt" -O demos.zip
        
        # Extract to .cache/factscore
        Expand-Archive -Path demos.zip -DestinationPath .cache\factscore\ -Force
        
        # Clean up zip file
        Remove-Item demos.zip -Force
        
        Write-Host "✓ Demo files downloaded and extracted" -ForegroundColor Green
    } catch {
        Write-Host "Error downloading demo files" -ForegroundColor Red
        Write-Host "Error details: $_" -ForegroundColor Yellow
        exit 1
    }
}
Write-Host ""

# Step 5: Verify installation
Write-Host "[5/5] Verifying installation..." -ForegroundColor Yellow
$allGood = $true

# Check Python packages
try {
    python -c "import factscore; import spacy; import torch; import transformers" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✓ Required Python packages found" -ForegroundColor Green
    } else {
        Write-Host "  ✗ Some Python packages missing" -ForegroundColor Red
        $allGood = $false
    }
} catch {
    Write-Host "  ✗ Error checking Python packages" -ForegroundColor Red
    $allGood = $false
}

# Check spaCy model
try {
    python -c "import spacy; nlp = spacy.load('en_core_web_sm')" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✓ spaCy model loaded successfully" -ForegroundColor Green
    } else {
        Write-Host "  ✗ spaCy model not found" -ForegroundColor Red
        $allGood = $false
    }
} catch {
    Write-Host "  ✗ Error loading spaCy model" -ForegroundColor Red
    $allGood = $false
}

# Check roberta_stopwords.txt
if (Test-Path "roberta_stopwords.txt") {
    Write-Host "  ✓ roberta_stopwords.txt found" -ForegroundColor Green
} else {
    Write-Host "  ✗ roberta_stopwords.txt missing" -ForegroundColor Red
    $allGood = $false
}

# Check demo files
if (Test-Path ".cache\factscore\demos\demons.json") {
    Write-Host "  ✓ Demo files found" -ForegroundColor Green
} else {
    Write-Host "  ✗ Demo files missing" -ForegroundColor Red
    $allGood = $false
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan

if ($allGood) {
    Write-Host "Setup completed successfully!" -ForegroundColor Green
    Write-Host ""
    Write-Host "You can now run:" -ForegroundColor White
    Write-Host "  python evaluate_my_summaries.py" -ForegroundColor Cyan
} else {
    Write-Host "Setup completed with errors." -ForegroundColor Red
    Write-Host "Please check the errors above and fix them." -ForegroundColor Yellow
}

Write-Host "========================================" -ForegroundColor Cyan
