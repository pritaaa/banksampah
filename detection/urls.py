from django.urls import path
from .views import detect_image   

urlpatterns = [
    path('detect/', detect_image),
]
