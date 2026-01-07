"""
Face Recognition Attendance System - Main Menu
"""
import os
import sys


def print_menu():
    """Display main menu."""
    print("\n" + "=" * 60)
    print("Face Recognition Attendance System")
    print("=" * 60)
    print("\n📋 Main Menu:")
    print("  1. Register New Face")
    print("  2. Vectorize Face Dataset")
    print("  3. Build FAISS Index")
    print("  4. Check Vectors & Index")
    print("  5. Run Real-Time Attendance (OpenCV)")
    print("  6. Launch Streamlit Web App")
    print("  7. Exit")
    print("\n" + "=" * 60)


def run_script(script_name):
    """Run a script and wait for completion."""
    script_path = os.path.join("scripts", script_name)
    
    if not os.path.exists(script_path):
        print(f"❌ Error: {script_path} not found")
        return
    
    print(f"\n🚀 Running {script_name}...\n")
    os.system(f"python {script_path}")
    
    input("\n✅ Press Enter to continue...")


def main():
    """Main menu loop."""
    while True:
        print_menu()
        
        choice = input("Enter your choice (1-7): ").strip()
        
        if choice == "1":
            run_script("register_face.py")
        
        elif choice == "2":
            run_script("vectorize_faceset.py")
        
        elif choice == "3":
            run_script("build_faiss_index.py")
        
        elif choice == "4":
            run_script("check_vectors.py")
        
        elif choice == "5":
            run_script("realtime_attendance.py")
        
        elif choice == "6":
            print("\n🚀 Launching Streamlit app...")
            print("   Press Ctrl+C to stop the server\n")
            os.system("streamlit run streamlit_app/app.py")
            input("\n✅ Press Enter to continue...")
        
        elif choice == "7":
            print("\n👋 Goodbye!")
            sys.exit(0)
        
        else:
            print("\n❌ Invalid choice. Please enter 1-7.")
            input("Press Enter to continue...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
