#!/bin/bash

# ISL Gesture Translator - Startup Script
# This script starts both backend and frontend servers

echo "🚀 Starting ISL Gesture Translator..."
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if conda environment exists
if conda env list | grep -q "ml"; then
    echo -e "${GREEN}✓${NC} Found conda environment 'ml'"
    PYTHON_CMD="conda run -n ml python"
else
    echo -e "${YELLOW}⚠${NC} Conda environment 'ml' not found, using system python"
    PYTHON_CMD="python"
fi

# Start Backend
echo ""
echo -e "${BLUE}Starting Backend Server...${NC}"
cd backend
$PYTHON_CMD app_api.py &
BACKEND_PID=$!
echo -e "${GREEN}✓${NC} Backend started (PID: $BACKEND_PID)"
cd ..

# Wait for backend to start
sleep 3

# Start Frontend
echo ""
echo -e "${BLUE}Starting Frontend Server...${NC}"
cd frontend

# Check if node_modules exists
if [ ! -d "node_modules" ]; then
    echo -e "${YELLOW}⚠${NC} Installing frontend dependencies..."
    npm install
fi

npm start &
FRONTEND_PID=$!
echo -e "${GREEN}✓${NC} Frontend started (PID: $FRONTEND_PID)"
cd ..

echo ""
echo -e "${GREEN}✓${NC} Both servers are running!"
echo ""
echo "📱 Frontend: http://localhost:3000"
echo "🔧 Backend:  http://localhost:5001"
echo ""
echo "Press Ctrl+C to stop both servers"
echo ""

# Wait for Ctrl+C
trap "echo ''; echo 'Stopping servers...'; kill $BACKEND_PID $FRONTEND_PID; exit" INT
wait

# Made with Bob
