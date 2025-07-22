"""
Test the Enhanced Skill Extractor
"""
import sys
import os

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_skill_extractor():
    """Test skill extractor functionality"""
    try:
        from src.utils.mongodb_client import get_database
        from src.core.enhanced_skill_extractor import EnhancedSkillExtractor
        
        print("Initializing Enhanced Skill Extractor...")
        db = get_database()
        
        # Initialize without NER model first (since we may not have it yet)
        extractor = EnhancedSkillExtractor(db, model_base_path="models/FINAL_NLP_MODEL")
        
        print(f"✓ Skill Extractor initialized")
        print(f"✓ Skills loaded: {len(extractor.skills_list)}")
        print(f"✓ Similarity matrix size: {len(extractor.similarity_matrix)}")
        
        # Test skill normalization
        test_skills = ["python", "javascript", "react", "machine learning", "data science"]
        
        print("\nTesting skill normalization:")
        for skill in test_skills:
            normalized = extractor.normalize_skill_enhanced(skill)
            if normalized:
                print(f"  '{skill}' -> '{normalized['name']}' (confidence: {normalized['confidence']:.2f})")
            else:
                print(f"  '{skill}' -> Not found")
        
        # Test similarity
        if extractor.skills_list:
            first_skill = extractor.skills_list[0]
            similar = extractor.get_similar_skills_enhanced(first_skill["_id"], top_n=3)
            print(f"\nSimilar skills to '{first_skill['name']}':")
            for sim_skill in similar:
                print(f"  {sim_skill['name']} (similarity: {sim_skill['similarity']:.3f})")
        
        print("\n🎉 Skill Extractor is working!")
        return True
        
    except Exception as e:
        print(f"❌ Error testing skill extractor: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_skill_extractor()