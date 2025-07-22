"""
Custom exceptions for the QRSCM recommendation system
"""

class QRSCMException(Exception):
    """Base exception for QRSCM system"""
    pass

class ValidationError(QRSCMException):
    """Raised when input validation fails"""
    pass

class ResourceNotFoundError(QRSCMException):
    """Raised when a requested resource is not found"""
    pass

class DatabaseError(QRSCMException):
    """Raised when database operations fail"""
    pass

class ModelError(QRSCMException):
    """Raised when ML model operations fail"""
    pass