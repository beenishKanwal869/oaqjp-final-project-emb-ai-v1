"""Offline tests: Watson is mocked so the logic can be verified anywhere."""
import json
import unittest
from unittest.mock import MagicMock, patch

from EmotionDetection import emotion_detector
from server import app

SCORES = {'anger': 0.0132, 'disgust': 0.0039, 'fear': 0.0098, 'joy': 0.9701, 'sadness': 0.0232}


def fake_response(status=200, scores=None):
    """Build a fake requests response."""
    resp = MagicMock()
    resp.status_code = status
    resp.text = json.dumps({'emotionPredictions': [{'emotion': scores or SCORES}]})
    return resp


class TestOffline(unittest.TestCase):
    """Verify formatting, error handling and the Flask route without the network."""

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_format_and_dominant(self, mock_post):
        """Output is a dict with the five emotions and the dominant one."""
        mock_post.return_value = fake_response()
        result = emotion_detector('I am glad this happened')
        self.assertEqual(result, {**SCORES, 'dominant_emotion': 'joy'})

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_blank_input_returns_none(self, mock_post):
        """A 400 from Watson gives all-None values."""
        mock_post.return_value = fake_response(status=400)
        result = emotion_detector('')
        self.assertTrue(all(value is None for value in result.values()))

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_flask_route(self, mock_post):
        """The route formats the answer, and handles invalid text."""
        client = app.test_client()
        mock_post.return_value = fake_response()
        body = client.get('/emotionDetector?textToAnalyze=I am glad').get_data(as_text=True)
        self.assertIn("'joy': 0.9701", body)
        self.assertTrue(body.endswith('The dominant emotion is joy.'))
        mock_post.return_value = fake_response(status=400)
        body = client.get('/emotionDetector?textToAnalyze=').get_data(as_text=True)
        self.assertEqual(body, 'Invalid text! Please try again!')
        self.assertEqual(client.get('/').status_code, 200)


if __name__ == '__main__':
    unittest.main()
