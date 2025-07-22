"""
Test database connection
"""
import sys
import os

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_database():
    """Test database connection"""
    try:
        from src.utils.mongodb_client import get_database
        
        db = get_database()
        
        # Test basic operations
        collections = db.list_collection_names()
        print(f"✓ Database connected successfully")
        print(f"✓ Available collections: {collections}")
        
        # Test a simple query (if collections exist)
        if 'users' in collections:
            user_count = db.users.count_documents({})
            print(f"✓ Users collection has {user_count} documents")
        
        if 'projects' in collections:
            project_count = db.projects.count_documents({})
            print(f"✓ Projects collection has {project_count} documents")
            
        if 'skills' in collections:
            skill_count = db.skills.count_documents({})
            print(f"✓ Skills collection has {skill_count} documents")
        
        return True
        
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        return False

if __name__ == "__main__":
    test_database()