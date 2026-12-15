Feature: Sentiment chat room
  As a participant
  I want join/leave notices and sentiment-tagged messages
  So that the room feels alive and honest

  Scenario: Join notification reaches existing members
    Given ada is already in the room
    When bob logs in
    Then ada receives a bob-joined notification

  Scenario: Chat message carries sentiment
    Given ada and bob in the room
    When bob sends "I love this great day"
    Then ada receives it labelled POSITIVE

  Scenario: Leave notification names the leaver
    Given ada and bob in the room
    When bob disconnects
    Then ada receives "bob has left the chat"
