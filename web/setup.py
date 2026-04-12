#!/usr/bin/env python3
"""
Quick setup script for the Virtual Glasses Try-On web platform

Run this script once to install all dependencies
"""

import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Run a command and report status"""
    print(f"\n{'='*60}")
    print(f"{description}...")
    print(f"{'='*60}")
    try:
        result = subprocess.run(command, shell=True, check=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed with error: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("VIRTUAL GLASSES TRY-ON - SETUP SCRIPT")
    print("="*60)
    
    # Get project root
    project_root = Path(__file__).parent
    backend_dir = project_root / "web" / "backend"
    frontend_dir = project_root / "web" / "frontend"
    
    print(f"\nProject root: {project_root}")
    print(f"Backend: {backend_dir}")
    print(f"Frontend: {frontend_dir}")
    
    # Backend setup
    print("\n" + "="*60)
    print("BACKEND SETUP")
    print("="*60)
    
    backend_success = run_command(
        f"{sys.executable} -m pip install --upgrade pip",
        "Upgrading pip"
    )
    
    if backend_success:
        backend_success = run_command(
            f"{sys.executable} -m pip install -r {backend_dir / 'requirements.txt'}",
            "Installing backend dependencies (FastAPI, uvicorn, etc.)"
        )
    
    # Frontend setup
    print("\n" + "="*60)
    print("FRONTEND SETUP")
    print("="*60)
    
    frontend_success = run_command(
        f"cd {frontend_dir} && npm install",
        "Installing frontend dependencies (React, Vite, Tailwind)"
    )
    
    # Summary
    print("\n" + "="*60)
    print("SETUP SUMMARY")
    print("="*60)
    
    if backend_success and frontend_success:
        print("\n✓ All dependencies installed successfully!")
        print("\nTo run the application:")
        print(f"\n  Terminal 1 (Backend):")
        print(f"    cd {backend_dir}")
        print(f"    python app.py")
        print(f"\n  Terminal 2 (Frontend):")
        print(f"    cd {frontend_dir}")
        print(f"    npm run dev")
        print(f"\n  Then open: http://localhost:5173")
    else:
        print("\n✗ Some installations failed. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
