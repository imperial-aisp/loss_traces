#!/usr/bin/env python3
"""
Test script for the membership inference attack pipeline.

This script runs a minimal version of the pipeline with reduced epochs and shadow models
to quickly validate that all components work correctly.
"""

import os
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_test():
    """Run a minimal test of the attack pipeline."""
    print("🧪 TESTING ATTACK PIPELINE")
    print("=" * 50)
    
    # Test configuration
    test_exp_id = "pipeline_test"
    
    try:
        # Test 1: Check status (should show no models exist)
        print("\n📋 Test 1: Checking initial status...")
        result = subprocess.run([
            "python", "run_attack_pipeline.py",
            "--exp_id", test_exp_id,
            "--status"
        ], capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("✅ Status check successful")
            print(result.stdout)
        else:
            print("❌ Status check failed")
            print(result.stderr)
            return False
            
        # Test 2: Train target model with minimal settings
        print("\n🎯 Test 2: Training minimal target model...")
        result = subprocess.run([
            "python", "main.py",
            "--arch", "simple_convnet",  # Use smallest model
            "--track_computed_loss",
            "--dataset", "CIFAR10",
            "--seed", "2546",
            "--batchsize", "128",
            "--lr", "0.01",
            "--epochs", "2",  # Just 2 epochs for testing
            "--exp_id", test_exp_id
        ], capture_output=True, text=True, timeout=300)  # 5 min timeout
        
        if result.returncode == 0:
            print("✅ Target model training successful")
        else:
            print("❌ Target model training failed")
            print("STDERR:", result.stderr)
            print("STDOUT:", result.stdout)
            return False
            
        # Test 3: Train minimal shadow models
        print("\n👥 Test 3: Training minimal shadow models...")
        result = subprocess.run([
            "python", "main.py",
            "--arch", "simple_convnet",
            "--track_computed_loss",
            "--dataset", "CIFAR10",
            "--seed", "2546",
            "--batchsize", "128",
            "--lr", "0.01",
            "--epochs", "2",  # Just 2 epochs for testing
            "--exp_id", test_exp_id,
            "--shadow_count", "4",  # Only 4 shadow models for testing
            "--model_start", "0",
            "--model_stop", "4"
        ], capture_output=True, text=True, timeout=600)  # 10 min timeout
        
        if result.returncode == 0:
            print("✅ Shadow model training successful")
        else:
            print("❌ Shadow model training failed")
            print("STDERR:", result.stderr)
            print("STDOUT:", result.stdout)
            return False
            
        # Test 4: Run attack
        print("\n🔍 Test 4: Running LiRA attack...")
        result = subprocess.run([
            "python", "attacks.py",
            "--exp_id", test_exp_id,
            "--attack", "LiRA",
            "--arch", "simple_convnet",
            "--dataset", "CIFAR10",
            "--target_id", "target"
        ], capture_output=True, text=True, timeout=300)  # 5 min timeout
        
        if result.returncode == 0:
            print("✅ LiRA attack successful")
        else:
            print("❌ LiRA attack failed")
            print("STDERR:", result.stderr)
            print("STDOUT:", result.stdout)
            return False
            
        # Test 5: Final status check
        print("\n📋 Test 5: Final status check...")
        result = subprocess.run([
            "python", "run_attack_pipeline.py",
            "--exp_id", test_exp_id,
            "--n_shadows", "4",  # Match what we trained
            "--arch", "simple_convnet",
            "--status"
        ], capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("✅ Final status check successful")
            print(result.stdout)
        else:
            print("❌ Final status check failed")
            print(result.stderr)
            return False
            
        print("\n🎉 ALL TESTS PASSED!")
        print("The attack pipeline is working correctly.")
        
        return True
        
    except subprocess.TimeoutExpired:
        print("❌ Test timed out")
        return False
    except Exception as e:
        print(f"❌ Test failed with exception: {e}")
        return False

def cleanup_test(test_exp_id):
    """Clean up test files."""
    print(f"\n🧹 Cleaning up test files for {test_exp_id}...")
    
    from config import MODEL_DIR, STORAGE_DIR
    
    # Remove test models
    model_dir = Path(MODEL_DIR) / test_exp_id
    if model_dir.exists():
        shutil.rmtree(model_dir)
        print(f"Removed {model_dir}")
    
    # Remove test results
    storage_dir = Path(STORAGE_DIR)
    test_files = [
        storage_dir / "lira_scores" / f"{test_exp_id}_target",
        storage_dir / "scaled_logits_intermediate" / f"{test_exp_id}.pt",
        storage_dir / "losses" / f"{test_exp_id}.pq"
    ]
    
    for file_path in test_files:
        if file_path.exists():
            file_path.unlink()
            print(f"Removed {file_path}")

def main():
    """Main test function."""
    print("🧪 MEMBERSHIP INFERENCE ATTACK PIPELINE TEST")
    print("This will run a minimal version of the pipeline to validate functionality.")
    print("It uses 2 epochs and only 4 shadow models for speed.")
    
    # Ask for confirmation
    response = input("\nContinue with test? [y/N]: ")
    if response.lower() not in ['y', 'yes']:
        print("Test cancelled.")
        return
    
    test_exp_id = "pipeline_test"
    
    try:
        success = run_test()
        
        if success:
            print(f"\n✅ PIPELINE TEST SUCCESSFUL!")
            print("You can now run the full pipeline with confidence.")
        else:
            print(f"\n❌ PIPELINE TEST FAILED!")
            print("Please check the error messages above and fix any issues.")
            
    finally:
        # Always clean up
        cleanup_test(test_exp_id)
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 